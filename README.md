# Chemical Information Chatbot Agent — AD203 Homework 2, Group 2

**Group members: Li An Annie Lin, Suraj Godithi, Anisha Jaiswal, Faris Raza**

A conversational Q&A agent for chemicals. A locally-run Qwen3-4B reads the user's free text and
decides *what was asked*; RDKit computes the answers.

---

## Running it

```
conda env create -f environment.yml
conda activate cdd203-hw2
python Homework2.py
```

The model downloads itself on first run (Qwen3-4B, several minutes to an hour). No model weights or
absolute paths are stored in this repository.

Ask about **molecular weight, logP, TPSA, hydrogen bond donors, hydrogen bond acceptors, rotatable
bonds, number of rings, number of aromatic rings** for any SMILES, in whatever phrasing and spelling
you like, several at once if you want. Type `quit` to leave.

## Writeup 1 — system prompt design, and routing to tool calls

**The system prompt.** Our central design decision was that the language model must never answer a
chemistry question. `DemoWhyPromptingAloneIsInsufficient.py` shows why: asked directly, Qwen3-4B
invents plausible numbers. So the system prompt casts the model as a *routing layer* whose only
output is a JSON object naming the (SMILES, property) pairs the user asked about — it is explicitly
forbidden to compute or state a numeric answer, and told not to judge whether a SMILES is valid,
because both of those are jobs for code that cannot hallucinate. Everything else in the prompt
serves the assignment's robustness requirement: the model is told that users misspell words, use
odd punctuation and capitalisation, and phrase requests as questions, commands or fragments, and
that it must interpret intent rather than match wording. Keeping the output to one rigid JSON shape
is what makes "what is molecular wght of CCO…and lphilicity of::: c1ccccc1??????" and "Calculate
the molecular weight of CCO and logP of c1ccccc1." land on identical downstream behaviour: both
become the same two-element `queries` list. Distinguishing the two failure modes the assignment
treats differently — an off-topic question versus a missing SMILES — is done with two separate
booleans, `off_topic` and `no_smiles`, rather than one, so the agent can tell the user it only
answers the eight questions in the first case and ask for a SMILES in the second.

**Routing.** The JSON comes back as text, is parsed with `json.loads`, and an unparseable reply is
caught and answered with an apology rather than a crash. Each entry in `queries` is then looked up
in a `property_tools` dictionary mapping the eight property keys to a display name and the RDKit
call that computes it (`Descriptors.MolWt`, `Crippen.MolLogP`, `rdMolDescriptors.CalcTPSA`,
`Lipinski.NumHDonors`, and so on), so adding or renaming a property is a one-line change in one
place. The SMILES is validated with `Chem.MolFromSmiles` at this point, not by the model; a `None`
return produces the "please provide a valid SMILES string" message, and a string that looks like a
molecule *name* additionally gets a hint about the nickname feature. Only then is the RDKit function
called and its result formatted by type — two decimal places and a unit for molecular weight and
TPSA, two decimals for logP, a bare integer for the five counts. Because routing is a dictionary
lookup over a validated list, one prompt naturally yields several answers: the loop simply runs once
per entry.

## Writeup 2 — the two additional features

**Feature 1 — conversation memory.** The template rebuilds the message list from scratch every
iteration, so the model has no idea what was asked a moment ago, and "How about for CCO?" is
meaningless to it. The `ConversationMemory` class keeps a small structured summary of the session —
the properties and molecules of the most recent request, any nicknames the user has given molecules,
and every answer produced — and prepends it to each new message as a `CONVERSATION MEMORY` block, so
the router can resolve a follow-up against it. Resolution is deliberately cautious: a molecule the
router pulled from memory is *dropped* unless the user's own words actually referred back to one
(`it`, `that`, `the same`, `both`, and so on), so a bare "what is the molecular weight?" still asks
for a SMILES instead of silently reusing an old molecule. Nicknames are validated before being
stored — a name that is itself parseable as SMILES is refused, as is a nickname for an invalid
molecule. **To try it:** ask "logP of CCO", then "How about for CCN?" (reuses the property), then
"what about its TPSA?" (reuses the molecule); say "save CC(=O)Oc1ccccc1C(=O)O as aspirin" and then
ask "molecular weight of aspirin"; and type `history`, `memory`, or `forget` at any prompt, which
are answered directly without troubling the model.

**Feature 2 — four more chemistry tools, served over MCP.** The required eight are all
single-molecule descriptors, so the agent cannot say whether a compound is drug-like, what two
SMILES strings have in common, or whether two strings are even the same compound. This feature adds
four tools that answer those questions, and serves them to the agent over the Model Context Protocol
rather than calling them in-process: `drug_likeness` (QED, plus each Lipinski rule-of-5 and Veber
bound with the amount by which it is exceeded — "fails on molecular weight by 368 Da" rather than
just "fails"), `identity` (canonical SMILES, InChIKey, formula, exact mass — which is what settles
"are these the same molecule?", something no descriptor can), `scaffold` (the Bemis-Murcko
framework), and `similarity` (Tanimoto on Morgan fingerprints). Technically it is three layers:
`chem_tools.py` holds pure RDKit functions returning plain dictionaries and has no MCP dependency,
so it is testable alone; `chem_mcp_server.py` exposes them with `mcp.server.MCPServer` and
`@mcp.tool()`, deriving each tool's JSON schema from its type hints and its description from its
docstring, and speaks MCP over stdio; and `chem_mcp_client.py` bridges that async protocol into this
synchronous `input()` loop by running one event loop on a daemon thread and holding a single
connection open for the whole session, which costs about 3 seconds once rather than restarting a
server subprocess on every question. The server starts on first use, so a user who never asks for
these never pays for it, and if the SDK or the server is missing the feature degrades to an
explanatory message while the required eight keep working untouched. **To try it:** ask "is
CC(=O)Oc1ccccc1C(=O)O drug-like?", "what's the InChIKey of CCO?", "what is the scaffold of
CC(=O)Oc1ccccc1C(=O)O?", or "how similar are CCO and CCN?". It composes with feature 1, so "save
CC(=O)Oc1ccccc1C(=O)O as aspirin" then "what's its scaffold?" also works, and the answers appear in
`history`.

> **Note on extra credit #2.** The agent does use an MCP server for RDKit tool calls, but for these
> four tools rather than for the required eight, which are still computed in-process. Pointing the
> eight at the server as well would be a contained change now that the client exists — the tools
> would move from `property_tools` into `chem_mcp_server.py` and the loop would call
> `mcp_tools.call(...)` — but it rewrites the required path that carries 55% of the grade, so it
> should be a group decision rather than a unilateral one, and would need its own round of testing.

## Writeup 3 — how we used generative AI

*(Each of us is accounting only for our own use.)*

**Faris:** I used Claude (Claude Code) throughout feature 2. It wrote the first draft of the four
tool functions, the MCP server and the synchronous client, and I had it verify the parts I could not
take on trust: it checked the installed SDK's real API rather than the one in the tutorials — the
widely-published `from mcp.server.fastmcp import FastMCP` does not exist in the pinned `mcp==2.3.0`
and would have failed at import — and it wrote the three test suites that now cover this feature. It
also found the bug that mattered most: the three `if not queries ...` guards would have refused a
pure tool request with "I can only answer questions about…", because a scaffold question is
off-topic as far as the eight properties are concerned. I reviewed and directed the design decisions
(three layers, one persistent connection, lazy start, graceful degradation) and checked the
chemistry against PubChem.

**Anisha:** TODO — Anisha to add one or two sentences on her own LLM use for the system prompt.

**Li An:** TODO — Li An to add one or two sentences on her own LLM use for the tool routing.

**Suraj:** TODO — Suraj to add one or two sentences on his own LLM use for the memory feature.

## What is in this repository

| File | |
|---|---|
| `Homework2.py` | the agent — **this is the submission file** |
| `Homework2-TEMPLATE.py` | the original template, kept so the changes stay reviewable |
| `chem_tools.py` | feature 2: the four tools as pure RDKit functions |
| `chem_mcp_server.py` | feature 2: those tools served over MCP (stdio) |
| `chem_mcp_client.py` | feature 2: the synchronous client the agent uses |
| `test_chem_tools.py` | 23 checks on the chemistry, no MCP needed |
| `test_mcp_e2e.py` | 37 checks over a live MCP connection |
| `test_routing.py` | 46 checks driving the real `Homework2.py` with the model stubbed |
| `tools/build_homework2.py` | how `Homework2.py` was generated from the template |
| `environment.yml` | the pinned environment, unchanged from the one provided |

`environment.yml` is the one supplied with the assignment; feature 2 needs no packages beyond it
(`mcp==2.3.0` is already pinned there).

### Tests

```
conda run -n cdd203-hw2 python -I test_chem_tools.py   # 23 passed
conda run -n cdd203-hw2 python -I test_mcp_e2e.py      # 37 passed
conda run -n cdd203-hw2 python -I test_routing.py      # 46 passed
```

`test_routing.py` runs the real `Homework2.py` as a subprocess and replays canned router JSON in
place of Qwen's output, so the guards, the routing, the memory and the MCP calls are all exercised
against real RDKit without the 8 GB model download. The stub lives in `tests/fake_llm/` and is on
the import path only while that test runs.

**Not covered by any test:** whether Qwen3-4B reliably emits the new `extras` key for the four
tools. That needs the real model, which has not been run against this prompt.

### One change outside feature 2, for the group to be aware of

Hardening feature 2 turned up the same latent crash in two methods that predate it. `resolve()` and
`save_nicknames()` both read values straight out of the router's JSON with the
`(value or "").strip()` idiom, which raises `AttributeError` if the model puts a list or a number
where a string belongs — `{"smiles": ["CCO", "CCN"]}`, say. Because the only `try` in the chat loop
covers `json.loads` alone, that exception unwinds the whole `while True` and ends the session, so
every answer after it is lost too. Both now check the type and drop a malformed item instead.
Well-formed input takes exactly the same path as before; `test_routing.py` covers both. The same
reasoning is why a router reply that is valid JSON but *not an object* (a bare list, string or
number — all of which `json.loads` accepts) is now re-raised as a `JSONDecodeError` and answered
with the existing apology.
