# Chemical Information Chatbot Agent

AD203 Homework 2, Group 2

## Group Members

* Li An Annie Lin
* Suraj Godithi
* Anisha Jaiswal
* Faris Raza

## Setup and Usage

Create and activate the pinned homework environment, then start the agent:

```
conda env create -f environment.yml
conda activate cdd203-hw2
python Homework2.py
```

The first run downloads `Qwen/Qwen3-4B` from Hugging Face, which can take several minutes or longer. Later runs use the cached weights. No model weights or local paths are stored in the repository. `environment.yml` is the one provided with the assignment; nothing beyond it is needed, since `mcp==2.3.0` is already pinned there.

On startup the agent prints `(RDKit tools connected over MCP: 12 tools on the chemistry server.)`. After that, ask about any of the eight properties for any SMILES string, in any phrasing, with typos, and several at once if you like. Type `quit` or `exit` to stop. Type `history` to list every answer from the session, `memory` to see what the agent is remembering, and `forget` or `reset` to clear it.

Files:

* `Homework2.py`: the agent (the submission file)
* `chem_tools.py`: the RDKit functions behind every tool
* `chem_mcp_server.py`: the MCP server that exposes those functions
* `chem_mcp_client.py`: the client `Homework2.py` uses to talk to the server
* `test_chem_tools.py`, `test_mcp_e2e.py`, `test_routing.py`, `tests/fake_llm/`: automated tests
* `Homework2-TEMPLATE.py`: the original template, kept for reference
* `tools/build_homework2.py`: the script that originally generated `Homework2.py` from the template. The extra credit was added to `Homework2.py` directly afterwards, so do not re-run it.

## Design Writeup

The system prompt treats Qwen as a router, not as the thing that answers. Asked directly, Qwen3-4B makes up plausible numbers (which `DemoWhyPromptingAloneIsInsufficient.py` shows), so the prompt forbids it from stating any value or judging whether a SMILES is valid. Its only output is one JSON object with a fixed shape: a `queries` list of `{smiles, property}` pairs using eight fixed property keys, an `extras` list for the feature 2 tools, a `save_names` list for nicknames, and two flags, `off_topic` and `no_smiles`. Keeping those flags separate lets the agent tell "you asked about something I don't support" apart from "you forgot the SMILES", which the assignment treats differently. The prompt tells the model that users misspell words, use odd punctuation and capitalisation, and ask several things in one message, and that it should read for intent. It also has short examples for follow-ups, nicknames and the extra tools. Because every phrasing of the same question becomes the same JSON, the four example prompts in the assignment ("Calculate the molecular weight of CCO and logP of c1ccccc1." through "what is molecular wght of CCO......and lphilicity of::: c1ccccc1??????!!!!!!!") all produce the same answer.

The Python code parses the reply with `json.loads`. A reply that isn't a JSON object gets an apology instead of a crash, and every field is type-checked, so a malformed item is dropped rather than ending the session. The router can write up to 1024 tokens, so a long request such as all eight properties of two molecules is not cut off. Each `(SMILES, property)` pair is then sent to the RDKit MCP server as a single tool call named after the property key (`molecular_weight`, `logp`, `tpsa`, `h_bond_donors`, `h_bond_acceptors`, `rotatable_bonds`, `num_rings`, `num_aromatic_rings`). The server validates the SMILES and runs the RDKit function (`Descriptors.MolWt`, `Crippen.MolLogP`, `rdMolDescriptors.CalcTPSA`, `Lipinski.NumHDonors`, `Lipinski.NumHAcceptors`, `Lipinski.NumRotatableBonds`, `Lipinski.RingCount`, `Lipinski.NumAromaticRings`). An invalid SMILES gets "Please provide a valid SMILES string". A missing SMILES gets the same request. Anything off-topic gets a list of the eight supported questions. Results are formatted the same way every time: two decimals plus a unit for molecular weight and TPSA, two decimals for logP, and whole numbers for the five counts.

## Extra Features

Feature 1: Conversational memory. The template rebuilds the chat from scratch every turn, so on its own the model can't answer "How about for CCO?". A `ConversationMemory` object keeps the properties and molecules from the last request, any nicknames the user has given molecules, and every answer so far. It adds that summary to the top of each new message, so the router can fill in what a follow-up leaves out. The code drops an old molecule the router reused unless the user actually referred back to it ("it", "its", "that", "both", and so on). That way a fresh "What is the molecular weight?" still asks for a SMILES instead of quietly reusing the last one. Nicknames are checked with RDKit before they are saved. To try it, ask `logP of CCO`, then `How about for CCN?` (reuses the property), then `what about its TPSA?` (reuses the molecule). Type `save CC(=O)Oc1ccccc1C(=O)O as aspirin`, then `molecular weight of aspirin`. Type `history`, `memory` or `forget` at any prompt.

Feature 2: Four more chemistry tools over MCP. The eight required properties describe one molecule at a time, so the agent couldn't say whether a compound is drug-like, what its core is, or how similar two molecules are. This feature adds four tools: `drug_likeness` (QED score plus each Lipinski rule-of-5 and Veber limit, with how far over the limit it is), `identity` (canonical SMILES, InChIKey, formula and exact mass, which also answers "are these two SMILES the same molecule?"), `scaffold` (the Bemis-Murcko core), and `similarity` (Tanimoto similarity on Morgan fingerprints). The RDKit code lives in `chem_tools.py`. `chem_mcp_server.py` serves it over MCP with `mcp.server.MCPServer` and `@mcp.tool()`. `chem_mcp_client.py` keeps one connection to the server open for the whole session on a background thread, so the blocking `input()` loop can call the tools without starting a new server for every question. The router puts these requests in its `extras` list, and they work with feature 1 (nicknames, "its"). To try it, ask `is CC(=O)Oc1ccccc1C(=O)O drug-like?`, `what's the InChIKey of CCO?`, `what is the scaffold of CC(=O)Oc1ccccc1C(=O)O?` or `how similar are CCO and CCN?`.

## Extra Credit

MCP server for the RDKit calls. All RDKit calls go through the MCP server, not just the four from feature 2. The server has twelve tools: the eight required properties plus the four extras. Each property tool is named after the router's property key, so routing needs no lookup table. If the server can't start, the agent says so and uses the same RDKit functions in-process, so the required questions keep working and give the same answers. One of the tests confirms the answers really come from the server: it changes the server's molecular weight function in a copy of the repo and checks that the agent's answer changes too. To see it, look for the "connected over MCP" line at startup and ask any of the eight questions.

Matching the user's tone. The answer itself is the same however a question is asked, as the assignment requires. The tone shows up in a line before the answer and, when the question was answered, a line after it. The code first labels the message as excited (`!!`, all caps), casual (slang like "yo", "lol", "u", "pls"), polite ("please", "would you", "grateful", "good afternoon"), frustrated ("ugh", "seriously"), terse or neutral, ignoring the SMILES so `CCO` doesn't read as shouting. For the first four, Qwen writes the opening line in a separate short generation with its own prompt, so the routing prompt is untouched. The code rejects that line if it has numbers, SMILES, words copied from the user, or hedging like "not sure", and uses a fixed line for that tone instead. Refusals get an apology in the user's style, all-lowercase writers get lowercase lines, and neutral or terse messages get the plain answer. To try it, compare `yo bro how many rings does c1ccc2ccccc2c1 got lol`, `Good afternoon. I would be most grateful if you could provide the TPSA of CC(=O)Nc1ccc(O)cc1.`, `OMG what is the logP of c1ccccc1!!!` and `yo whats the boiling point of CCO lol`.

## Generative AI Use

We used OpenCode and Claude Code as coding assistants throughout the project. They helped us go through the assignment requirements, plan the design, write and revise `Homework2.py` and the MCP server and client, debug cases where Qwen misread a prompt or returned unusable JSON, add checks against malformed model output, and write the automated tests. For example, they caught that the `FastMCP` import shown in most MCP tutorials does not exist in the pinned `mcp==2.3.0`, and that the router's original 256-token limit was cutting off long multi-property requests. We ran the code, the tests and the agent ourselves in the `cdd203-hw2` environment, checked the chemistry values against PubChem, and made the design decisions.

## Testing

```
conda run -n cdd203-hw2 python -I test_chem_tools.py   # 57 passed
conda run -n cdd203-hw2 python -I test_mcp_e2e.py      # 62 passed
conda run -n cdd203-hw2 python -I test_routing.py      # 70 passed
```

`test_chem_tools.py` checks the RDKit functions. `test_mcp_e2e.py` calls every tool over a live MCP connection. `test_routing.py` runs `Homework2.py` with Qwen replaced by a stub in `tests/fake_llm/` that replays fixed router JSON, so the routing, memory, MCP calls and tone lines are tested without the model download.

## Known Limitations

* Qwen can still misread an unusual prompt or return JSON the code can't use. The agent then asks the user to rephrase rather than guessing, but it does not retry on its own.
* Routing uses Qwen's default sampling settings, so the same prompt can occasionally be parsed differently on two runs. The numbers themselves always come from RDKit.
* The agent does not convert chemical names to SMILES. "logP of ibuprofen" is rejected as an invalid SMILES, with a hint to save the name as a nickname first.
* Tone detection uses keywords, so mixed or subtle styles fall back to the neutral, plain answer. Qwen's opening line is judged subjectively and is sometimes replaced by the fixed line.
* The automated tests stub out Qwen, so how well the real model routes is only checked by running the agent by hand.
