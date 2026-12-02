"""Build group_repo/Homework2.py from the group's Homework2-TEMPLATE.py.

Faris's wiring for additional feature 2 (the MCP chemistry server) is applied as a set of exact,
asserted replacements rather than by retyping the file, so that:
  - nothing of Anisha's TODO 1, Li An's TODO 2 or Suraj's conversation memory is altered by accident
  - the change set is auditable: every anchor below must match exactly once or the build fails
  - re-running it after the group edits the template re-applies the same wiring

    python -I build_homework2.py <repo dir>

The eight required descriptors (55% of the grade) keep their original code path untouched. The only
edits to existing lines are the three `if not queries ...` guards, which must also consider the new
`extras` list or a pure tool request would be answered with "I can only answer...".
"""
import io
import re
import sys
from pathlib import Path

REPO = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
SRC = REPO / "Homework2-TEMPLATE.py"
DST = REPO / "Homework2.py"

# The template has MIXED line endings -- the group edited it on different platforms, so the
# original lines are CRLF and their additions are LF. Normalise on load so the anchors below can be
# written with plain "\n", and write the result as LF throughout.
text = io.open(SRC, encoding="utf-8", newline="").read().replace("\r\n", "\n").replace("\r", "\n")
edits = []


def replace(old, new, label):
    global text
    assert text.count(old) == 1, f"anchor {label!r} matched {text.count(old)} times, expected 1"
    text = text.replace(old, new)
    edits.append(label)


def replace_re(pattern, new, label):
    """Same contract as replace(), for anchors where the template has stray trailing whitespace."""
    global text
    found = re.findall(pattern, text)
    assert len(found) == 1, f"anchor {label!r} matched {len(found)} times, expected 1"
    text = re.sub(pattern, new, text)
    edits.append(label)


# --------------------------------------------------------------------------------------
# 1. Header, so a reader knows this file is generated and where the parts came from.
# --------------------------------------------------------------------------------------
replace(
    "# ---------------------------------------------------------------------------\n"
    "# Imports\n"
    "# ---------------------------------------------------------------------------\n",
    '''# ===========================================================================
# AD203 Homework 2 - group 2
#   Faris Raza, Li An Annie Lin, Suraj Godithi, Anisha Jaiswal
#
# Required functionality : the eight RDKit descriptors, routed by a local Qwen3-4B
# Additional feature 1   : conversation memory (follow-ups, nicknames, history)
# Additional feature 2   : four further chemistry tools served over MCP
#
# GENERATED from Homework2-TEMPLATE.py by tools/build_homework2.py - edit the template
# and re-run that script rather than editing this file by hand.
# ===========================================================================

# ---------------------------------------------------------------------------
# Imports
# ---------------------------------------------------------------------------
''',
    "header",
)

# --------------------------------------------------------------------------------------
# 2. Import the MCP client. Guarded: if the module is missing the eight required
#    descriptors must still work, because they are 55% of the grade and owe this
#    feature nothing.
# --------------------------------------------------------------------------------------
replace(
    "from rdkit import Chem, rdBase\n"
    "from rdkit.Chem import Descriptors, Crippen, Lipinski, QED, rdMolDescriptors\n",
    '''from rdkit import Chem, rdBase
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
''',
    "mcp import",
)

# --------------------------------------------------------------------------------------
# 3. Teach the router about the four tools. They go in their own "extras" list rather than
#    into "queries", so the contract the required descriptors rely on is unchanged.
# --------------------------------------------------------------------------------------
replace(
    '''  "save_names": [
    {"name": "<a nickname the user wants to give a molecule>", "smiles": "<its SMILES>"}
  ]
}
''',
    '''  "save_names": [
    {"name": "<a nickname the user wants to give a molecule>", "smiles": "<its SMILES>"}
  ],
  "extras": [
    {"tool": "<one of the four extra tools below>", "smiles": "<the molecule>",
     "smiles_b": "<the second molecule, for similarity only>"}
  ]
}
''',
    "schema: extras key",
)

replace(
    '''- Never include explanations, markdown, or text outside the JSON object.
''',
    '''- Never include explanations, markdown, or text outside the JSON object.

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
''',
    "prompt: extras tools",
)

replace(
    '''  "what is the molecular weight?" -> {"queries": [], "off_topic": false, "no_smiles": true, "save_names": []}
''',
    '''  "what is the molecular weight?" -> {"queries": [], "off_topic": false, "no_smiles": true, "save_names": []}

Examples using the extra tools (memory: previous request = logp of CCO):
  "is CC(=O)Oc1ccccc1C(=O)O drug-like?" -> {"queries": [], "off_topic": false, "no_smiles": false, "save_names": [], "extras": [{"tool": "drug_likeness", "smiles": "CC(=O)Oc1ccccc1C(=O)O"}]}
  "whats its scafold" -> {"queries": [], "off_topic": false, "no_smiles": false, "save_names": [], "extras": [{"tool": "scaffold", "smiles": "CCO"}]}
  "how similar are CCO and CCN?" -> {"queries": [], "off_topic": false, "no_smiles": false, "save_names": [], "extras": [{"tool": "similarity", "smiles": "CCO", "smiles_b": "CCN"}]}
  "molecular weight and InChIKey of CCN" -> {"queries": [{"smiles": "CCN", "property": "molecular_weight"}], "off_topic": false, "no_smiles": false, "save_names": [], "extras": [{"tool": "identity", "smiles": "CCN"}]}
  "whats its boiling point" -> {"queries": [], "off_topic": true, "no_smiles": false, "save_names": [], "extras": []}
''',
    "prompt: extras examples",
)

# --------------------------------------------------------------------------------------
# 4. Resolve nicknames and back-references for the extras, reusing the memory feature's
#    own rules. Added as a NEW method so resolve() -- which the required path uses -- is
#    not touched.
# --------------------------------------------------------------------------------------
replace(
    "    def save_nicknames(self, items):\n",
    '''    def resolve_extras(self, extras, prompt):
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
''',
    "memory: resolve_extras",
)

# --------------------------------------------------------------------------------------
# 5. TODO 1.5 asks for the debug line to be deleted before submitting.
# --------------------------------------------------------------------------------------
# Regex, not a literal: the template has a stray trailing space after `response)`.
replace_re(
    r"[ \t]*# TODO 1\.5:[^\n]*\n[ \t]*# This line of code[^\n]*\n"
    r"[ \t]*# print\('LLM response so far: ', response\)[ \t]*\n\n",
    "",
    "TODO 1.5 debug line removed",
)

# --------------------------------------------------------------------------------------
# 5b. `json.loads` succeeding does not mean the model returned an OBJECT. Qwen can return a
#     bare list, string or number, all of which parse; `parsed_response.get(...)` then raises
#     AttributeError out of the chat loop and ends the session. Re-raising as JSONDecodeError
#     routes it to the apology the template already prints a few lines below.
# --------------------------------------------------------------------------------------
replace(
    "        parsed_response = json.loads(response)\n",
    '''        parsed_response = json.loads(response)
        if not isinstance(parsed_response, dict):
            raise json.JSONDecodeError(
                "the router returned valid JSON that is not an object", response or "", 0)
''',
    "router reply must be a JSON object",
)

# --------------------------------------------------------------------------------------
# 5c. The same "trust the JSON's types" hazard exists in the two methods beside resolve_extras,
#     which predate this feature. A crash there ends the session and loses every later answer,
#     so the eight required descriptors are worth the same two-line guard. Behaviour for
#     well-formed input is unchanged; only malformed values take a different path.
# --------------------------------------------------------------------------------------
replace(
    """        for query in queries:
            smiles = (query.get("smiles") or "").strip()
""",
    '''        for query in queries if isinstance(queries, list) else []:
            # Type-checked rather than trusted: a 4B router can emit a non-dict item, or a list
            # where a SMILES string belongs, and .get()/.strip() on those raises AttributeError
            # out of the chat loop. Dropping the item leaves the guards below to answer.
            if not isinstance(query, dict):
                continue
            smiles = query.get("smiles")
            smiles = smiles.strip() if isinstance(smiles, str) else ""
''',
    "resolve(): tolerate malformed query items",
)

replace(
    '''            name = (item.get("name") or "").strip().strip("'\\"")
            smiles = (item.get("smiles") or "").strip()
''',
    '''            name = item.get("name")
            name = name.strip().strip("'\\"") if isinstance(name, str) else ""
            smiles = item.get("smiles")
            smiles = smiles.strip() if isinstance(smiles, str) else ""
''',
    "save_nicknames(): tolerate malformed values",
)

# --------------------------------------------------------------------------------------
# 6. Resolve the extras alongside the queries.
# --------------------------------------------------------------------------------------
replace(
    """    queries, dropped_from_memory = memory.resolve(parsed_response.get("queries", []), prompt)
""",
    '''    # Additional feature 2: the router sometimes puts a tool request in "queries" with the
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
''',
    "resolve extras",
)

# --------------------------------------------------------------------------------------
# 7. The three early-exit guards must also consider extras. Without this, "what is the
#    scaffold of CCO?" is off_topic for the eight and would be refused outright.
# --------------------------------------------------------------------------------------
replace(
    '''    if not queries and (parsed_response.get("no_smiles", False) or dropped_from_memory):''',
    '''    if not queries and not extras and (parsed_response.get("no_smiles", False) or dropped_from_memory):''',
    "guard: no_smiles",
)
replace(
    """    # the message only named a molecule; it becomes "it" for the next turn
    if not queries and saved_smiles:
        memory.end_turn([], saved_smiles)
        continue
""",
    '''    # the message only named a molecule; it becomes "it" for the next turn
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
''',
    "guard: saved nickname only, and dropped-tool message",
)
# The off_topic guard becomes an unconditional catch-all. Before this, a router reply with no
# queries, no extras and off_topic false-or-absent produced NO OUTPUT AT ALL for that turn, which
# the assignment's "tell the user it only answers the 8 questions" requirement forbids. Reaching
# this line already means nothing was asked, nothing was saved, no SMILES was missing and nothing
# was dropped, so the message is always the right one.
replace(
    '''    # requests that are out of scope
    if not queries and parsed_response.get("off_topic", False):''',
    '''    # requests that are out of scope, plus anything else that left nothing to do
    if not queries and not extras:''',
    "guard: off_topic becomes a catch-all",
)

# --------------------------------------------------------------------------------------
# 8. Run the extras after the eight, then fold their molecules into memory so the next
#    follow-up ("and its logP?") can refer back to them.
# --------------------------------------------------------------------------------------
replace(
    '''    # Extra feature (memory): remember this turn for the next follow-up.
    memory.end_turn(turn_properties, turn_valid_smiles)
''',
    '''    # ---- Additional feature 2: the MCP chemistry tools --------------------------------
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
''',
    "run extras",
)

# --------------------------------------------------------------------------------------
# 9. Announce the extra tools, and shut the server down on the way out.
# --------------------------------------------------------------------------------------
replace(
    '''    "type 'history', 'memory', or 'forget' at any time."
)''',
    '''    "type 'history', 'memory', or 'forget' at any time.\\n"
    "I can also do drug-likeness (QED and the rule of 5), identity (formula, InChIKey, "
    "exact mass), the Bemis-Murcko scaffold, and Tanimoto similarity between two "
    "molecules - those four come from a chemistry server I talk to over MCP."
)''',
    "greeting",
)

text = text.rstrip("\n") + '''

# ---------------------------------------------------------------------------
# Shut the MCP server subprocess down on the way out.
# ---------------------------------------------------------------------------
if mcp_tools is not None:
    mcp_tools.close()
'''
edits.append("close on exit")

io.open(DST, "w", encoding="utf-8", newline="\n").write(text)
print(f"wrote {DST}  ({len(text.splitlines())} lines)")
print(f"applied {len(edits)} edits:")
for label in edits:
    print(f"  - {label}")
