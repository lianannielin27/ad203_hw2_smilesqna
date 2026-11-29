# ---------------------------------------------------------------------------
# Imports
# ---------------------------------------------------------------------------
# torch: the deep-learning framework the model runs on.
# transformers: Hugging Face library that gives us the model + tokenizer.
import torch
import json
import re
from transformers import AutoModelForCausalLM, AutoTokenizer
from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors, Crippen, Lipinski, QED, rdMolDescriptors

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
        for query in queries:
            smiles = (query.get("smiles") or "").strip()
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

    def save_nicknames(self, items):
        saved = []
        for item in items or []:
            if not isinstance(item, dict):
                continue
            name = (item.get("name") or "").strip().strip("'\"")
            smiles = (item.get("smiles") or "").strip()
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
    "type 'history', 'memory', or 'forget' at any time."
)
while True:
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
        output = model.generate(**inputs, max_new_tokens=256)

    # -----------------------------------------------------------------------
    # Decode and print just the newly generated text
    # -----------------------------------------------------------------------
    # `output` contains the prompt tokens followed by the generated tokens.
    # Slicing from `inputs.input_ids.shape[1]:` skips the prompt so we only
    # print what the model actually wrote. `skip_special_tokens=True` strips
    # chat-template markers from the printed string.
    response = tokenizer.decode(output[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)

    # TODO 1.5: Make sure you delete this line of code before submitting.
    # This line of code is simply here to help you to debug.
    # print('LLM response so far: ', response) 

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
    queries, dropped_from_memory = memory.resolve(parsed_response.get("queries", []), prompt)

    # requests with no smiles string
    if not queries and (parsed_response.get("no_smiles", False) or dropped_from_memory):
        print("Please provide a valid SMILES string.")
        continue

    # the message only named a molecule; it becomes "it" for the next turn
    if not queries and saved_smiles:
        memory.end_turn([], saved_smiles)
        continue

    # requests that are out of scope
    if not queries and parsed_response.get("off_topic", False):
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

        # convert smiles into rdkit molecule
        # Chem.MolFromSmiles returns None if rdkit cannot parse the SMILES
        mol = Chem.MolFromSmiles(smiles)

        if mol is None:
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

        # calling appropriate rdkit tool
        display_name, tool_function = property_tools[property_name]
        result = tool_function(mol)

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

