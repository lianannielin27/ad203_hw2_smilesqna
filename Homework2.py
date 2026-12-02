# ===========================================================================
# AD203 Homework 2 - group 2
#   Faris Raza, Li An Annie Lin, Suraj Godithi, Anisha Jaiswal
#
# Required functionality : the eight RDKit descriptors, routed by a local Qwen3-4B
# Additional feature 1   : conversation memory (follow-ups, nicknames, history)
# Additional feature 2   : four further chemistry tools served over MCP
# Extra credit           : (a) the eight required RDKit calls also go through the MCP
#                          server; (b) replies mimic the user's tone
#
# Originally GENERATED from Homework2-TEMPLATE.py by tools/build_homework2.py. The extra
# credit was then added to THIS file directly (every block is marked "Extra credit"), so
# re-running that script would overwrite it.
# ===========================================================================

# ---------------------------------------------------------------------------
# Imports
# ---------------------------------------------------------------------------
# torch: the deep-learning framework the model runs on.
# transformers: Hugging Face library that gives us the model + tokenizer.
import torch
import json
import re
import atexit  # extra credit (tone): atexit, io, sys are used to capture and restyle a turn's output
import io
import sys
from transformers import AutoModelForCausalLM, AutoTokenizer
from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors, Crippen, Lipinski, QED, rdMolDescriptors

# Additional feature 2: the four extra chemistry tools, reached over MCP. The import is guarded
# so that a missing chem_mcp_client.py degrades this one feature instead of taking down the
# eight required descriptors with it.
try:
    from chem_mcp_client import ChemMCPClient, describe as describe_tool, summary as summarise_tool
    from chem_mcp_client import TOOLS as MCP_TOOLS
    mcp_tools = ChemMCPClient()
except ImportError as _mcp_import_error:
    mcp_tools, MCP_TOOLS = None, {}
    print(f"(Extra chemistry tools unavailable: {_mcp_import_error}. "
          "The eight standard properties are unaffected.)")

# The four tool names, declared independently of whether that import succeeded. resolve_extras
# matches against THIS rather than against MCP_TOOLS, because MCP_TOOLS is empty when the client
# is missing -- and matching against an empty dict would silently drop every tool request, leaving
# the user with no answer and no explanation.
EXTRA_TOOL_NAMES = ("drug_likeness", "identity", "scaffold", "similarity")

# ---------------------------------------------------------------------------
# Model + device configuration
# ---------------------------------------------------------------------------
# The Hugging Face identifier for the model we're going to download and run.
model_id = "Qwen/Qwen3-4B"

# Pick the best available hardware to run the model on:
#   - "mps"  = Apple Silicon GPU (M1/M2/M3 Macs)
#   - "cuda" = NVIDIA GPU
#   - "cpu"  = fallback if neither GPU type is available
device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"

# ---------------------------------------------------------------------------
# System prompt  <-- EDIT ME to change the model's persona / behavior
# ---------------------------------------------------------------------------
# The system prompt is sent to the model before every user question. Use it
# to set tone, role, constraints, output format, etc.

# TODO 1: Write a system prompt here giving instructions to the
# AI model on how to handle the user's input.
SYSTEM_PROMPT = '''
You are a routing layer for a chemistry Q&A agent. You do NOT answer chemistry
questions yourself — your only job is to read the user's message and output a
JSON object describing what they want, so that downstream code can call RDKit
to compute the real answer.

The agent supports exactly these 8 properties, each computed from a SMILES string:
- molecular_weight
- logp              (lipophilicity / hydrophobicity)
- tpsa               (topological polar surface area)
- h_bond_donors
- h_bond_acceptors
- rotatable_bonds
- num_rings
- num_aromatic_rings

Read the user's message and extract every (SMILES string, property) pair being
asked about. Users may:
- misspell words ("lphilicity", "molecular wght")
- use unusual punctuation, spacing, or capitalization
- phrase it as a question, a command, or a sentence fragment
- ask about multiple properties and/or multiple SMILES strings in one message
Interpret their intent rather than matching exact wording.

Respond with ONLY a single JSON object, no other text, in exactly this shape:

{
  "queries": [
    {"smiles": "<the SMILES string as written>", "property": "<one of the 8 keys above>"}
  ],
  "off_topic": <true if the message asks about something other than these 8
                properties and is not just missing a SMILES>,
  "no_smiles": <true if the user clearly wants one of the 8 properties but gave
                no SMILES string at all and did not refer back to an earlier one>,
  "save_names": [
    {"name": "<a nickname the user wants to give a molecule>", "smiles": "<its SMILES>"}
  ],
  "extras": [
    {"tool": "<one of the four extra tools below>", "smiles": "<the molecule>",
     "smiles_b": "<the second molecule, for similarity only>"}
  ]
}

Rules:
- Do not validate or guess whether a SMILES string is chemically valid — just
  extract it as written. Validation happens downstream.
- Do not compute or state any numeric answer yourself.
- If a message asks for a property not in the list (e.g. "what's its boiling
  point?"), do not include it in "queries" — set "off_topic": true instead.
- If nothing in the message relates to the 8 properties, "queries" should be
  an empty list and "off_topic": true.
- Never include explanations, markdown, or text outside the JSON object.

Extra tools (additional feature 2):
Beyond the 8 properties above, four more chemistry tools are available. Requests for
these go in "extras", NEVER in "queries":
- drug_likeness : QED score plus the Lipinski rule-of-5 and Veber bounds, with each
                  violation quantified. Use for "is it drug-like", "does it pass the
                  rule of 5", "Lipinski", "how oral is it".
- identity      : canonical SMILES, InChIKey, molecular formula, exact mass. Use for
                  "what is this molecule", "its formula", "its InChIKey", "its exact
                  mass", and "are these two SMILES the same molecule".
- scaffold      : the Bemis-Murcko scaffold (ring systems, side chains stripped). Use
                  for "the core", "the scaffold", "the framework", "strip the side chains".
- similarity    : Tanimoto similarity between TWO molecules. Use for "how similar are
                  A and B", "how close is A to B". Put the first molecule in "smiles"
                  and the second in "smiles_b".

Rules for "extras":
- "extras" is an empty list when none of the four tools is being asked for.
- A request for one of these four tools is NOT off_topic, and does NOT belong in "queries".
- Set "off_topic": true only when the message asks for something that neither the 8
  properties nor these 4 tools can answer (boiling point, synthesis routes, price).
- The same misspelling and phrasing tolerance applies: "is CCO druglike", "whats the
  scafold of", "inchi key plz" all route to the right tool.
- One message may mix both kinds: "molecular weight and scaffold of CCO" fills in
  "queries" (molecular_weight) and "extras" (scaffold) together.
- The memory rules below apply to "extras" too: "what about its scaffold?" reuses the
  previous molecule, and a saved nickname may be used in place of a SMILES.

Conversation memory (extra feature):
Each message you receive starts with a CONVERSATION MEMORY block describing
the user's previous request and any molecule nicknames they saved, followed
by the NEW MESSAGE. Only extract requests from the NEW MESSAGE, but use the
memory to fill in whatever the new message leaves out:
- New SMILES but no property ("How about for CCO?", "and c1ccccc1?",
  "same for CCN"): reuse EVERY property from the previous request, once per
  new SMILES.
- A property but the molecule is referred to with words like "it", "its",
  "that", "this one", "the same molecule", "both", "them", "the first one",
  "the second one": reuse the matching SMILES from the previous request.
- A saved nickname used in place of a SMILES ("logP of aspirin"): put the
  nickname itself in "smiles". It is translated to the real SMILES downstream.
- A molecule name that is NOT in the saved nicknames ("logP of ibuprofen"):
  put the name itself in "smiles" exactly as written. Never substitute the
  SMILES of a different molecule.
- A property with no SMILES and NO reference back to an earlier molecule
  ("what is the molecular weight?"): "queries" is empty and "no_smiles" is
  true. Never reuse an old molecule just because the new message lacks one.
- Naming a molecule ("save CCO as ethanol", "call that one aspirin"): add
  {"name", "smiles"} to "save_names", using the memory to find the SMILES for
  "that"/"it". A naming request is NOT off_topic.
- "save_names" is an empty list when the user is not naming anything.

Examples (memory: previous request = logp of CCO):
  "How about for CCN?" -> {"queries": [{"smiles": "CCN", "property": "logp"}], "off_topic": false, "no_smiles": false, "save_names": []}
  "what about its tpsa" -> {"queries": [{"smiles": "CCO", "property": "tpsa"}], "off_topic": false, "no_smiles": false, "save_names": []}
  "call it ethanol" -> {"queries": [], "off_topic": false, "no_smiles": false, "save_names": [{"name": "ethanol", "smiles": "CCO"}]}
  "what is the molecular weight?" -> {"queries": [], "off_topic": false, "no_smiles": true, "save_names": []}

Examples using the extra tools (memory: previous request = logp of CCO):
  "is CC(=O)Oc1ccccc1C(=O)O drug-like?" -> {"queries": [], "off_topic": false, "no_smiles": false, "save_names": [], "extras": [{"tool": "drug_likeness", "smiles": "CC(=O)Oc1ccccc1C(=O)O"}]}
  "whats its scafold" -> {"queries": [], "off_topic": false, "no_smiles": false, "save_names": [], "extras": [{"tool": "scaffold", "smiles": "CCO"}]}
  "how similar are CCO and CCN?" -> {"queries": [], "off_topic": false, "no_smiles": false, "save_names": [], "extras": [{"tool": "similarity", "smiles": "CCO", "smiles_b": "CCN"}]}
  "molecular weight and InChIKey of CCN" -> {"queries": [{"smiles": "CCN", "property": "molecular_weight"}], "off_topic": false, "no_smiles": false, "save_names": [], "extras": [{"tool": "identity", "smiles": "CCN"}]}
  "whats its boiling point" -> {"queries": [], "off_topic": true, "no_smiles": false, "save_names": [], "extras": []}
'''

# ---------------------------------------------------------------------------
# Extra feature: conversation memory
# ---------------------------------------------------------------------------
# The template rebuilds `messages` from scratch every turn, so Qwen has no idea
# what was asked before. ConversationMemory keeps a small structured summary of
# the session (last properties, last molecules, user-chosen nicknames, and
# every answer given) and prepends it to each new message, so the router can
# resolve follow-ups such as:
#   "How about for CCO?"          -> reuse the previous property
#   "what about its TPSA?"        -> reuse the previous molecule
#   "save CCO as ethanol"         -> nickname a molecule, then "logP of ethanol"
# It also answers a few session commands directly, without calling the LLM:
#   history | memory | forget | forget <nickname>
class ConversationMemory:
    # Words that signal the user is pointing back at an earlier molecule.
    # Used as a safety net so a bare "what is the molecular weight?" still
    # asks for a SMILES instead of silently reusing an old one.
    REFERS_BACK = re.compile(
        r"\b(it|its|it's|that|this|those|these|them|they|their|both|all|same|"
        r"previous|prior|last|above|earlier|former|latter|first|second|third|"
        r"one|ones|molecule|molecules|compound|compounds|structure)\b",
        re.IGNORECASE,
    )

    def __init__(self):
        self.forget_all()

    def forget_all(self):
        self.last_properties = []  # property keys from the most recent request
        self.recent_smiles = []    # valid SMILES from the most recent request
        self.nicknames = {}        # lowercase nickname -> (nickname, SMILES)
        self.history = []          # (molecule label, property name, value text)

    # ---- building the LLM input --------------------------------------------
    def build_user_message(self, prompt):
        properties = ", ".join(self.last_properties) or "none"
        molecules = "  ".join(
            f"{i}) {s}" for i, s in enumerate(self.recent_smiles, start=1)
        ) or "none"
        nicknames = ", ".join(
            f"{name} = {smiles}" for name, smiles in self.nicknames.values()
        ) or "none"
        return (
            "CONVERSATION MEMORY:\n"
            f"Previous request properties: {properties}\n"
            f"Previous request molecules: {molecules}\n"
            f"Saved nicknames: {nicknames}\n"
            "\n"
            "NEW MESSAGE:\n"
            f"{prompt}"
        )

    # ---- interpreting the LLM output ---------------------------------------
    def _nickname_in(self, smiles, prompt):
        lowered = prompt.lower()
        return any(
            saved == smiles and name.lower() in lowered
            for name, saved in self.nicknames.values()
        )

    def resolve(self, queries, prompt):
        """Swap nicknames for SMILES and drop molecules the router pulled from
        memory without the user actually referring back to them.

        Returns (resolved queries, whether anything was dropped)."""
        refers_back = bool(self.REFERS_BACK.search(prompt))
        resolved, dropped = [], False
        for query in queries if isinstance(queries, list) else []:
            # Type-checked rather than trusted: a 4B router can emit a non-dict item, or a list
            # where a SMILES string belongs, and .get()/.strip() on those raises AttributeError
            # out of the chat loop. Dropping the item leaves the guards below to answer.
            if not isinstance(query, dict):
                continue
            smiles = query.get("smiles")
            smiles = smiles.strip() if isinstance(smiles, str) else ""
            nickname = self.nicknames.get(smiles.lower())
            if nickname:
                smiles = nickname[1]
            elif (
                smiles in self.recent_smiles
                and smiles not in prompt
                and not refers_back
                and not self._nickname_in(smiles, prompt)
            ):
                dropped = True
                continue
            entry = {"smiles": smiles, "property": query.get("property")}
            if entry not in resolved:
                resolved.append(entry)
        return resolved, dropped

    def resolve_extras(self, extras, prompt):
        """The same nickname / back-reference resolution as resolve(), for MCP tool requests.

        Returns (resolved, dropped). `resolved` is a list of {"tool", "args"} with args named as
        the MCP server expects (`smiles`, or `smiles_a` + `smiles_b` for similarity). `dropped`
        says whether any request was discarded, so the caller can explain itself rather than
        answering with silence.

        Every value is type-checked rather than trusted. The router is a 4 billion parameter
        model; a list or an int where a string belongs ("smiles": ["CCO", "CCN"] is an easy way
        for it to collapse the two-field similarity schema) would otherwise raise out of the chat
        loop and end the session, taking the eight required descriptors down with it."""
        refers_back = bool(self.REFERS_BACK.search(prompt))
        resolved, dropped = [], False
        for item in extras or []:
            # An item that names no tool we have is not a dropped tool request -- it is the
            # router mangling something, or the user asking for a capability that does not
            # exist. `dropped` is set only below, where a tool WAS recognised but its molecules
            # could not be resolved, so those two cases get different replies: this one falls
            # through to the "I only answer the 8 questions" message.
            if not isinstance(item, dict):
                continue
            tool = item.get("tool")
            tool = tool.strip() if isinstance(tool, str) else ""
            if tool not in EXTRA_TOOL_NAMES:
                continue
            # The router is told to use "smiles" and "smiles_b"; the server wants
            # "smiles_a"/"smiles_b" for similarity and "smiles" for the rest.
            if tool == "similarity":
                wanted = [("smiles_a", item.get("smiles_a") or item.get("smiles")),
                          ("smiles_b", item.get("smiles_b"))]
            else:
                wanted = [("smiles", item.get("smiles"))]
            args, complete, stale = {}, True, False
            for name, raw in wanted:
                value = raw.strip() if isinstance(raw, str) else ""
                nickname = self.nicknames.get(value.lower())
                if nickname:
                    value = nickname[1]
                elif not value and refers_back and self.recent_smiles:
                    # "what about its scaffold?" - only ever reuse a molecule when the
                    # user actually pointed back at one, matching resolve()'s caution.
                    value = self.recent_smiles[0]
                elif (value in self.recent_smiles and value not in prompt
                      and not refers_back and not self._nickname_in(value, prompt)):
                    # resolve()'s drop rule, applied here too: a molecule the router echoed out
                    # of memory while the user pointed at nothing is not a request. Without
                    # this, a stale echo keeps `extras` non-empty and so suppresses all three
                    # of the guards below, and the agent silently re-answers the last question.
                    complete, stale = False, True
                    break
                if not value:
                    complete = False
                    break
                args[name] = value
            if not complete:
                # A stale echo is not something the user asked for, so it must not produce the
                # "I couldn't tell which molecule you meant" reply either -- the guards below
                # should answer the question the user actually typed. Only a tool request whose
                # molecules genuinely could not be resolved counts as dropped.
                dropped = dropped or not stale
                continue
            entry = {"tool": tool, "args": args}
            if entry not in resolved:
                resolved.append(entry)
        return resolved, dropped

    def save_nicknames(self, items):
        saved = []
        for item in items or []:
            if not isinstance(item, dict):
                continue
            name = item.get("name")
            name = name.strip().strip("'\"") if isinstance(name, str) else ""
            smiles = item.get("smiles")
            smiles = smiles.strip() if isinstance(smiles, str) else ""
            smiles = self.nicknames.get(smiles.lower(), (None, smiles))[1]
            if not name or not smiles:
                continue
            with rdBase.BlockLogs():  # a name failing to parse is expected
                name_is_smiles = Chem.MolFromSmiles(name) is not None
            if name_is_smiles:
                print(f"'{name}' is itself a valid SMILES string, so I can't use it as a nickname.")
                continue
            if Chem.MolFromSmiles(smiles) is None:
                print(f"I couldn't save '{name}': '{smiles}' is not a valid SMILES string.")
                continue
            self.nicknames[name.lower()] = (name, smiles)
            saved.append(smiles)
            print(f"Got it! I'll remember {smiles} as '{name}'. Try asking about '{name}' by name.")
        return saved

    def label(self, smiles):
        for name, saved in self.nicknames.values():
            if saved == smiles:
                return f"{name} ({smiles})"
        return smiles

    def record_result(self, smiles, display_name, value_text):
        self.history.append((self.label(smiles), display_name, value_text))

    def end_turn(self, properties, valid_smiles):
        """Remember this turn's properties/molecules for the next follow-up.
        Each half is only overwritten when this turn supplied it, so e.g. an
        invalid SMILES doesn't wipe out the property the user just asked for."""
        if properties:
            self.last_properties = list(dict.fromkeys(properties))
        if valid_smiles:
            self.recent_smiles = list(dict.fromkeys(valid_smiles))

    # ---- session commands (answered without the LLM) -----------------------
    def handle_command(self, prompt):
        command = re.sub(r"[^\w\s]", "", prompt).strip().lower()

        if command in {"history", "show history"}:
            if not self.history:
                print("Nothing computed yet this session.")
                return True
            width = max(len(label) for label, _, _ in self.history)
            print("Everything I've calculated this session:")
            for i, (label, display_name, value_text) in enumerate(self.history, start=1):
                print(f"  {i:>2}. {label:<{width}}  {display_name}: {value_text}")
            return True

        if command in {"memory", "show memory", "what do you remember"}:
            print("Here's what I'm remembering right now:")
            print(f"  Last properties : {', '.join(self.last_properties) or 'none'}")
            print(f"  Last molecules  : {', '.join(map(self.label, self.recent_smiles)) or 'none'}")
            names = ", ".join(f"{n} = {s}" for n, s in self.nicknames.values())
            print(f"  Nicknames       : {names or 'none'}")
            print(f"  Answers so far  : {len(self.history)} (type 'history' to see them)")
            return True

        if command in {"forget", "forget everything", "reset", "clear memory"}:
            self.forget_all()
            print("Memory cleared. Starting fresh!")
            return True

        if command.startswith("forget "):
            name = command[len("forget "):].strip()
            if name in self.nicknames:
                saved_name, smiles = self.nicknames.pop(name)
                print(f"Forgot the nickname '{saved_name}' ({smiles}).")
                return True

        return False


memory = ConversationMemory()


# ---------------------------------------------------------------------------
# Extra credit (a): the eight required RDKit calls go through the MCP server
# ---------------------------------------------------------------------------
# Each router property key is also the name of an MCP tool on chem_mcp_server.py, so a
# (SMILES, property) pair becomes one `mcp_tools.call(property_name, smiles=...)`. If the server
# is not available, the same RDKit function from `property_tools` runs in-process instead, so
# the required functionality never depends on MCP being up.
def compute_property(property_name, smiles, property_tools):
    """Return the RDKit value for one property, or None if the SMILES is invalid."""
    if mcp_tools is not None and mcp_tools.available:
        payload = mcp_tools.call(property_name, smiles=smiles)
        if payload.get("ok"):
            return payload["result"]["value"]
        if payload.get("error") == "invalid_smiles":
            return None
        # Any other failure is the transport, not the molecule: fall back to in-process RDKit.
    mol = Chem.MolFromSmiles(smiles)
    return None if mol is None else property_tools[property_name][1](mol)


# Start the server now rather than on first use, since every descriptor question needs it.
if mcp_tools is not None and mcp_tools.start():
    print(f"(RDKit tools connected over MCP: {len(mcp_tools.tools)} tools on the chemistry server.)")
elif mcp_tools is not None:
    print(f"(The MCP chemistry server is unavailable ({mcp_tools.error}); "
          "computing the eight properties with RDKit in-process instead.)")


# ---------------------------------------------------------------------------
# Extra credit (b): mimic the user's tone
# ---------------------------------------------------------------------------
# The answer itself never changes with phrasing (same numbers, same sentences), as the
# assignment requires. Tone only adds an opening line before it, and for answers a closing line
# after it. Qwen writes the opening line in the user's style; the harness rejects it if it holds
# anything factual (digits, SMILES characters) or parrots the user, and then uses a fixed line for
# the detected tone instead. Neutral and terse messages get the plain answer, exactly as before.
#
# How it hooks in: ToneMatcher.begin() captures everything the turn prints, and finish() (called
# at the top of the next loop iteration, so every `continue` path is covered) prints it wrapped.
TONE_PROMPT = '''You write the opening line of a chemistry assistant's reply, in the SAME style as the user.
Copy their slang, formality, capitalization and punctuation: a "yo lol" user gets slang, a
"Would you kindly" user gets formal and polite, a "!!!!" user gets excitement, an annoyed user gets
an apologetic, sympathetic line.
Rules:
- One line, at most 12 words.
- No numbers, no SMILES strings, no chemistry facts or results. It is only a greeting or acknowledgement.
- Never repeat the user's own words back to them.
- If the situation says you cannot answer, the line should apologise in their style.
Output only the line.'''

TONE_EXAMPLES = [
    ("Situation: answering their question\nUser message: yo whats the logp of CCO lol",
     "yo! gotchu, here's the scoop lol"),
    ("Situation: answering their question\nUser message: Would you kindly tell me the TPSA of CCO? Thank you.",
     "Certainly, I would be delighted to help with that."),
    ("Situation: answering their question\nUser message: OMG what is the MW of c1ccccc1!!!",
     "OMG yes, let's do this!!!"),
    ("Situation: answering their question\nUser message: ugh third time asking, just give me the logP of CCO",
     "So sorry for the trouble, here it is."),
    ("Situation: cannot answer it, or needs more information\nUser message: yo whats the boiling point of CCO",
     "ah my bad dude, can't help with that one."),
    ("Situation: cannot answer it, or needs more information\nUser message: Could you please tell me the melting point of aspirin?",
     "I'm terribly sorry, but that is outside what I can do."),
]

SLANG = {"yo", "hey", "sup", "dude", "bro", "lol", "lmao", "gimme", "wanna", "gonna", "pls", "plz",
         "thx", "ty", "u", "ur", "ya", "hiya", "yeah", "yep", "omg", "btw", "idk", "kinda", "tho",
         "whats", "lmk", "fam", "ngl", "rn"}
POLITE = re.compile(r"\bplease\b|\bkindly\b|\bcould you\b|\bwould you\b|\bwould it be\b|\bi'?d like\b|"
                    r"\bi would like\b|\bthank|\bhappen to know\b|\bmay i\b|\bif you don'?t mind\b|"
                    r"\bappreciate\b|\bgrateful\b|\bgood (morning|afternoon|evening)\b|\bdear\b")
FRUSTRATED = re.compile(r"\bugh+\b|\bwtf\b|\bseriously\b|\bannoying\b|\bcome on\b|\bfrustrat|"
                        r"\bwhy (won'?t|doesn'?t|can'?t)\b|\bdamn\b|\balready asked\b")
CHEM_ACRONYMS = {"TPSA", "HBD", "HBA", "QED", "SMILES", "PSA", "MW", "LOGP", "RDKIT", "MCP"}

INTROS = {
    "excited": "Ooh, fun one!! Here you go:",
    "casual": "Hey! Here's what I got:",
    "polite": "Certainly! Here are the results you asked for:",
    "frustrated": "Sorry for the hassle. Here are the numbers:",
}
OUTROS = {
    "excited": "Hope that helps!!",
    "casual": "lmk if u need anything else!",
    "polite": "Happy to help. Please let me know if you would like anything else.",
    "frustrated": "Let me know if anything still looks off.",
}
APOLOGIES = {
    "excited": "Oops!!",
    "casual": "hmm, my bad!",
    "polite": "I'm very sorry about this.",
    "frustrated": "Sorry about that.",
}


def _without_smiles(text):
    """The user's text with SMILES-looking tokens removed, so 'CCO' doesn't read as shouting."""
    for smiles in _smiles_in(text):
        text = text.replace(smiles, " ")
    return text


def _smiles_in(text):
    """SMILES in the user's text. Matches runs of SMILES-alphabet characters, so "CCO…….and" and
    "c1ccccc1!!!" still yield their SMILES and the punctuation around them is left alone."""
    found = []
    for run in re.findall(r"[A-Za-z0-9@+\-\[\]()=#$/\\%]+", text):
        with rdBase.BlockLogs():
            if len(run) > 1 and Chem.MolFromSmiles(run) is not None:
                found.append(run)
    return sorted(found, key=len, reverse=True)  # longest first, so "CCO" can't split "CCOC"


def detect_tone(text):
    """One of excited / casual / polite / frustrated / terse / neutral, from surface signals."""
    plain = _without_smiles(text)
    lowered = plain.lower()
    words = re.findall(r"[a-z']+", lowered)
    shouted = [w for w in re.findall(r"\b[A-Z]{3,}\b", plain) if w not in CHEM_ACRONYMS]
    if FRUSTRATED.search(lowered):
        return "frustrated"
    if plain.count("!") >= 2 or len(shouted) >= 2:
        return "excited"
    if SLANG & set(words):
        return "casual"
    if POLITE.search(lowered):
        return "polite"
    if len(words) <= 4 and "?" not in plain:
        return "terse"
    return "neutral"


def writes_in_lowercase(text):
    letters = re.sub(r"[^A-Za-z]", "", _without_smiles(text))
    return len(letters) >= 8 and letters == letters.lower()


HEDGES = re.compile(r"\bnot sure\b|\bunsure\b|\bno idea\b|\bdon'?t know\b|\bcan'?t\b|\bcannot\b|"
                    r"\bsorry\b|\bunfortunately\b|\bmaybe\b|\bnot certain\b", re.IGNORECASE)


def clean_opener(opener, user_text, answered=True):
    """Accept the LLM's opening line only if it is short and contains no facts; else None.

    On an answered turn it must not hedge either ("not sure about that part"), since the
    answer below it is computed by RDKit and is not in doubt."""
    if not isinstance(opener, str):
        return None
    opener = re.sub(r"<think>.*?</think>", "", opener, flags=re.S).strip()
    opener = next((line for line in opener.splitlines() if line.strip()), "")
    opener = opener.strip().strip("\"'“”").strip()
    if not opener or len(opener) > 100 or len(opener.split()) > 14:
        return None
    if re.search(r"[0-9()\[\]=#@\\/{}<>]", opener):
        return None
    if answered and HEDGES.search(opener.replace("’", "'")):
        return None
    if any(smiles in opener for smiles in _smiles_in(user_text)):
        return None
    # It should answer the user, not parrot them: reject 3 words in a row copied from the prompt.
    def trigrams(s):
        w = re.findall(r"[a-z']+", s.lower())
        return {tuple(w[i:i + 3]) for i in range(len(w) - 2)}
    if trigrams(opener) & trigrams(user_text):
        return None
    if opener[-1] in ",;-—":  # "Good afternoon," reads oddly on its own line
        opener = opener[:-1].rstrip() + "!"
    return opener


def write_opener(user_text, answered):
    """Ask Qwen for a one-line opener in the user's style. Never raises; None on any failure."""
    situation = "answering their question" if answered else "cannot answer it, or needs more information"
    messages = [{"role": "system", "content": TONE_PROMPT}]
    for example_in, example_out in TONE_EXAMPLES:
        messages += [{"role": "user", "content": example_in},
                     {"role": "assistant", "content": example_out}]
    messages.append({"role": "user", "content": f"Situation: {situation}\nUser message: {user_text}"})
    try:
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)
        inputs = tokenizer(text, return_tensors="pt").to(device)
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=40, do_sample=False,
                                    temperature=None, top_p=None, top_k=None)
        return clean_opener(tokenizer.decode(output[0, inputs.input_ids.shape[1]:],
                                             skip_special_tokens=True), user_text, answered)
    except Exception:
        return None


class ToneMatcher:
    def __init__(self):
        self._buffer = None
        atexit.register(self._restore)

    def begin(self, user_text):
        """Start capturing this turn's output."""
        self._user_text = user_text
        self._answers_before = len(memory.history)
        self._nicknames_before = len(memory.nicknames)
        self._stdout, self._buffer = sys.stdout, io.StringIO()
        sys.stdout = self._buffer

    def _restore(self):
        """Stop capturing and return what was captured (also used at exit if a turn crashed)."""
        if self._buffer is None:
            return ""
        body, self._buffer = self._buffer.getvalue().rstrip("\n"), None
        sys.stdout = self._stdout
        return body

    def finish(self):
        """Print the captured turn, wrapped in lines that match the user's tone."""
        if self._buffer is None:  # nothing captured: a session command, or the first prompt
            return
        body = self._restore()
        if not body:
            return
        tone = detect_tone(self._user_text)
        if tone in ("neutral", "terse"):
            print(body)  # unchanged: a plain question gets a plain answer
            return
        answered = (len(memory.history) > self._answers_before
                    or len(memory.nicknames) > self._nicknames_before)
        opener = write_opener(self._user_text, answered)
        intro = opener or (INTROS if answered else APOLOGIES)[tone]
        outro = OUTROS[tone] if answered else ""
        if writes_in_lowercase(self._user_text):
            intro, outro = intro.lower(), outro.lower()
        print("\n".join(part for part in (intro, body, outro) if part))


tone = ToneMatcher()

# ---------------------------------------------------------------------------
# Load the tokenizer and model
# ---------------------------------------------------------------------------
# Tokenizer: converts text <-> token IDs the model understands.
tokenizer = AutoTokenizer.from_pretrained(model_id)

# Model: downloads the weights (first run only) and moves them onto `device`.
# Pick a precision that works on the current hardware:
#   - MPS (Apple Silicon): float16 (bfloat16 is not supported on MPS)
#   - CUDA (NVIDIA GPU):   float16 (works on all CUDA GPUs; saves memory)
#   - CPU (Windows/Linux/Mac without a GPU): float32 (half precision is
#     often slow or unsupported for many ops on CPU)
if device == "cpu":
    dtype = torch.float32
else:
    dtype = torch.float16
model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device)

# ---------------------------------------------------------------------------
# Chat loop
# ---------------------------------------------------------------------------
# Keep asking the user for prompts until they type "quit" or "exit"
# (or press Ctrl+C). Each turn is independent — the model does NOT remember
# previous questions in this loop, since we rebuild `messages` from scratch
# every iteration. Instead, ConversationMemory (above) injects a compact
# summary of earlier turns into each new message.
print(
    "Ask me about molecular weight, logP, TPSA, H-bond donors/acceptors, "
    "rotatable bonds, rings, or aromatic rings of any SMILES.\n"
    "I remember the conversation: try follow-ups like 'How about for CCO?' or "
    "'what about its TPSA?', nickname molecules ('save CCO as ethanol'), and "
    "type 'history', 'memory', or 'forget' at any time.\n"
    "I can also do drug-likeness (QED and the rule of 5), identity (formula, InChIKey, "
    "exact mass), the Bemis-Murcko scaffold, and Tanimoto similarity between two "
    "molecules. All of these, the eight properties included, come from an RDKit chemistry "
    "server I talk to over MCP."
)
while True:
    # Extra credit (tone): print the previous turn's captured reply, styled to the user's tone.
    tone.finish()
    prompt = input("\nPrompt (type 'quit' to exit): ")
    if prompt.strip().lower() in {"quit", "exit"}:
        break

    # Session commands (history / memory / forget) never need the LLM.
    if memory.handle_command(prompt):
        continue

    # -----------------------------------------------------------------------
    # Prepare the prompt for the model
    # -----------------------------------------------------------------------
    # 1) Build the chat as a list of role/content dicts. The system message
    #    comes first so the model reads it before the user's question.
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": memory.build_user_message(prompt)},
    ]

    # 2) Wrap the messages in the model's chat template (adds the special
    #    role/turn tokens Qwen expects). `add_generation_prompt=True` appends
    #    the marker that tells the model "your turn to reply."
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)

    # 3) Turn the formatted text into tensors of token IDs, and move them
    #    onto the same device as the model.
    inputs = tokenizer(text, return_tensors="pt").to(device)

    # -----------------------------------------------------------------------
    # Generate a response
    # -----------------------------------------------------------------------
    # `inference_mode` disables gradient tracking -> faster and uses less
    # memory since we're only doing a forward pass, not training.
    with torch.inference_mode():
        # 1024, not 256: each (SMILES, property) pair costs ~20 tokens of JSON, so "all eight
        # properties of A and B" ran past 256, was cut off mid-JSON, and was refused as unparseable.
        # Generation stops at the end of the JSON, so short questions are no slower.
        output = model.generate(**inputs, max_new_tokens=1024)

    # -----------------------------------------------------------------------
    # Decode and print just the newly generated text
    # -----------------------------------------------------------------------
    # `output` contains the prompt tokens followed by the generated tokens.
    # Slicing from `inputs.input_ids.shape[1]:` skips the prompt so we only
    # print what the model actually wrote. `skip_special_tokens=True` strips
    # chat-template markers from the printed string.
    response = tokenizer.decode(output[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)

    # Extra credit (tone): capture this turn's output so tone.finish() can wrap it.
    tone.begin(prompt)

    # -----------------------------------------------------------------------
    # Do your work to do the tool calls based on LLM response
    # -----------------------------------------------------------------------
    
    # TODO 2: Based on the output of the LLM, make the appropriate tool
    # calls to RDKit and output the response in a user friendly manner.
    # Have fun in this part of the code!

  #Parse the LLM response and route requests to RDKit
    # map each property name used by Qwen to:
    #   1) a user-friendly display name
    #   2) the appropriate RDKit calculation
    property_tools = {
        "molecular_weight": ("Molecular weight", lambda mol: Descriptors.MolWt(mol)),
        "logp": ("LogP", lambda mol: Crippen.MolLogP(mol)),
        "tpsa": ("TPSA", lambda mol: rdMolDescriptors.CalcTPSA(mol)),
        "h_bond_donors": ("Hydrogen bond donors", lambda mol: Lipinski.NumHDonors(mol)),
        "h_bond_acceptors": ("Hydrogen bond acceptors", lambda mol: Lipinski.NumHAcceptors(mol)),
        "rotatable_bonds": ("Rotatable bonds", lambda mol: Lipinski.NumRotatableBonds(mol)),
        "num_rings": ("Number of rings", lambda mol: Lipinski.RingCount(mol)),
        "num_aromatic_rings": ("Number of aromatic rings", lambda mol: Lipinski.NumAromaticRings(mol)),
    }

    try:
        parsed_response = json.loads(response)
        if not isinstance(parsed_response, dict):
            raise json.JSONDecodeError(
                "the router returned valid JSON that is not an object", response or "", 0)

    except json.JSONDecodeError:
        print(
            "Sorry, I couldn't understand that request. "
            "Please ask about a supported chemical property and provide a SMILES string."
        )
        continue

    # Extra feature (memory): store any nicknames the user just defined
    # ("save CCO as ethanol", "call that one aspirin").
    saved_smiles = memory.save_nicknames(parsed_response.get("save_names", []))

    # Extra feature (memory): swap nicknames for their SMILES, and drop any
    # molecule the router reused from memory without the user referring back.
    # Additional feature 2: the router sometimes puts a tool request in "queries" with the
    # tool's own name as the property -- an easy mistake for a small model, since the two lists
    # are described a few lines apart. Left there, property_tools has no such key and the user is
    # told the agent does not support "scaffold", which it does. Move those across first.
    _incoming = parsed_response.get("queries")
    if isinstance(_incoming, list):
        _kept, _misrouted = [], []
        for _query in _incoming:
            _property = _query.get("property") if isinstance(_query, dict) else None
            if isinstance(_property, str) and _property.strip().lower() in EXTRA_TOOL_NAMES:
                _misrouted.append({"tool": _property.strip().lower(),
                                   "smiles": _query.get("smiles")})
            else:
                _kept.append(_query)
        if _misrouted:
            _existing = parsed_response.get("extras")
            parsed_response["queries"] = _kept
            parsed_response["extras"] = (_existing if isinstance(_existing, list) else []) + _misrouted

    queries, dropped_from_memory = memory.resolve(parsed_response.get("queries", []), prompt)

    # Additional feature 2: tool requests the eight descriptors cannot answer. Resolved here
    # so the guards below can tell "nothing to do" from "nothing for the eight, but a tool
    # call to make".
    extras, extras_dropped = memory.resolve_extras(parsed_response.get("extras", []), prompt)

    # requests with no smiles string
    if not queries and not extras and (parsed_response.get("no_smiles", False) or dropped_from_memory):
        print("Please provide a valid SMILES string.")
        continue

    # the message only named a molecule; it becomes "it" for the next turn
    if not queries and not extras and saved_smiles:
        memory.end_turn([], saved_smiles)
        continue

    # A tool was asked for but nothing survived resolution -- an unknown tool name, a similarity
    # request with only one molecule, a molecule the router could not supply. Say so: the generic
    # "I only answer the 8 questions" reply below would be wrong, since these four ARE supported,
    # and saying nothing at all would be worse.
    if not queries and not extras and extras_dropped:
        print(
            "I can do drug-likeness, identity (formula and InChIKey), the Bemis-Murcko scaffold, "
            "and similarity between two molecules - but I couldn't tell which molecule you meant. "
            "Similarity needs two SMILES strings; the other three need one."
        )
        continue

    # requests that are out of scope, plus anything else that left nothing to do
    if not queries and not extras:
        print(
            "I can only answer questions about molecular weight, logP, TPSA, "
            "hydrogen bond donors, hydrogen bond acceptors, rotatable bonds, "
            "number of rings, and number of aromatic rings."
        )
        continue

    turn_properties, turn_valid_smiles = [], []

    # smiles : requested property
    for query in queries:

        smiles = query.get("smiles")
        property_name = query.get("property")

        if property_name in property_tools:
            turn_properties.append(property_name)

        if not smiles:
            print("Please provide a valid SMILES string.")
            continue

        if property_name not in property_tools:
            print(
                f"I don't support the property '{property_name}'. "
                "Please ask about one of the 8 supported properties."
            )
            continue

        # Extra credit (a): the RDKit call goes through the MCP server (in-process fallback).
        # compute_property returns None if RDKit cannot parse the SMILES.
        result = compute_property(property_name, smiles, property_tools)

        if result is None:
            print(
                f"'{smiles}' is not a valid SMILES string. "
                "Please provide a valid SMILES string."
            )
            # looks like a molecule name -> point at the nickname feature
            if smiles.isalpha() and len(smiles) > 3:
                print(
                    f"(If '{smiles}' is a molecule name, you can teach me it once: "
                    f"'save <its SMILES> as {smiles}'.)"
                )
            continue

        turn_valid_smiles.append(smiles)

        display_name = property_tools[property_name][0]

        if property_name == "molecular_weight":
            value_text = f"{result:.2f} g/mol"
        elif property_name == "logp":
            value_text = f"{result:.2f}"
        elif property_name == "tpsa":
            value_text = f"{result:.2f} Å²"
        else:
            # These properties return counts.
            value_text = f"{int(result)}"

        print(f"{display_name} of {memory.label(smiles)}: {value_text}")
        memory.record_result(smiles, display_name, value_text)

    # ---- Additional feature 2: the MCP chemistry tools --------------------------------
    for request in extras:
        tool, args = request["tool"], request["args"]

        if mcp_tools is None:
            print("My extra chemistry tools aren't loaded, so I can't answer that one. "
                  "The eight standard properties still work.")
            break
        # Started on first use, not at launch: a user who never asks for these never pays
        # the ~3s server start, and the required descriptors never wait on it.
        if not mcp_tools.start():
            print(f"My extra chemistry tools aren't available ({mcp_tools.error}). "
                  "The eight standard properties still work.")
            break

        payload = mcp_tools.call(tool, **args)
        print(describe_tool(tool, payload, " and ".join(memory.label(s) for s in args.values())))
        if payload.get("ok"):
            for smiles in args.values():
                turn_valid_smiles.append(smiles)
            memory.record_result(list(args.values())[0], MCP_TOOLS[tool][0],
                                 summarise_tool(tool, payload))

    # Extra feature (memory): remember this turn for the next follow-up.
    memory.end_turn(turn_properties, turn_valid_smiles)

    # if on topic and valid query but has unsupported version, let user know what part is unsupported
    if parsed_response.get("off_topic", False) and queries:
        print(
            "Note: Part of your request was outside the properties I support. "
            "I can answer molecular weight, logP, TPSA, hydrogen bond donors, "
            "hydrogen bond acceptors, rotatable bonds, number of rings, and "
            "number of aromatic rings."
        )

# ---------------------------------------------------------------------------
# Shut the MCP server subprocess down on the way out.
# ---------------------------------------------------------------------------
if mcp_tools is not None:
    mcp_tools.close()
