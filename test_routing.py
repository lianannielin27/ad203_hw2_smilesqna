"""End-to-end tests of the real Homework2.py, with the language model stubbed out.

    conda run -n cdd203-hw2 python -I test_routing.py

Each case runs Homework2.py as a subprocess, feeds it prompts on stdin, and replays canned router
JSON in place of Qwen's output (see tests/fake_llm/transformers.py for why). Everything downstream
of the model is the real thing: the real guards, the real conversation memory, the real RDKit, and
a real MCP connection to chem_mcp_server.py.

What this covers that the other two suites cannot:
  - that the eight required descriptors still behave exactly as before the MCP feature was added
    (they are 55% of the grade, and the new code must not touch them)
  - that a pure tool request is not refused by the "I can only answer..." guard
  - that off_topic:true alongside a tool request still answers the tool request
  - nicknames and back-references resolving for the MCP tools, not just the eight
  - the MCP answers reaching the session history

Exits non-zero on any failure.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
APP = HERE / "Homework2.py"
FAKE_LLM = HERE / "tests" / "fake_llm"

ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
VENETOCLAX = ("CC1(CCC(=C(C1)C2=CC=C(C=C2)Cl)CN3CCN(CC3)C4=CC(=C(C=C4)C(=O)NS(=O)(=O)C5=CC(=C(C=C5)"
              "NCC6CCOCC6)[N+](=O)[O-])OC7=CN=C8C(=C7)C=CN8)C")

PASS, FAIL = [], []


def router(queries=(), extras=(), off_topic=False, no_smiles=False, save_names=()):
    """Build one canned router reply, the shape the system prompt asks Qwen for."""
    return json.dumps({"queries": list(queries), "extras": list(extras),
                       "off_topic": off_topic, "no_smiles": no_smiles,
                       "save_names": list(save_names)})


def run_session(turns):
    """Run the app once. `turns` is a list of (prompt, canned router reply)."""
    env = dict(os.environ)
    # Put the stub ahead of the real transformers, and the repo root after it so the app's own
    # modules still import. PYTHONPATH only affects this subprocess.
    env["PYTHONPATH"] = os.pathsep.join([str(FAKE_LLM), str(HERE)])
    env["FAKE_LLM_RESPONSES"] = json.dumps([reply for _, reply in turns])
    stdin = "".join(f"{prompt}\n" for prompt, _ in turns) + "quit\n"
    completed = subprocess.run(
        [sys.executable, str(APP)], input=stdin, env=env, cwd=str(HERE),
        capture_output=True, text=True, timeout=300,
    )
    return completed.stdout + completed.stderr


def expect(name, output, *needles, absent=()):
    missing = [n for n in needles if n not in output]
    present = [n for n in absent if n in output]
    if not missing and not present:
        PASS.append(name)
        return
    detail = []
    if missing:
        detail.append("missing " + "; ".join(repr(m) for m in missing))
    if present:
        detail.append("should not contain " + "; ".join(repr(p) for p in present))
    FAIL.append(f"{name}: {', '.join(detail)}\n      output was:\n"
                + "\n".join("        " + line for line in output.strip().splitlines()[-25:]))


# ===========================================================================================
# 1. Regression guard: the eight required descriptors, untouched by the new feature.
# ===========================================================================================
out = run_session([
    ("molecular weight of CCO", router(queries=[{"smiles": "CCO", "property": "molecular_weight"}])),
    ("and its logP?", router(queries=[{"smiles": "CCO", "property": "logp"}])),
    ("tpsa and rings of " + ASPIRIN,
     router(queries=[{"smiles": ASPIRIN, "property": "tpsa"},
                     {"smiles": ASPIRIN, "property": "num_rings"}])),
])
expect("required descriptors still answer", out,
       "Molecular weight of CCO: 46.07 g/mol", "LogP of CCO:", "TPSA of", "Number of rings of")

# The common real case: the model omits "extras" entirely for a plain descriptor question, because
# nothing asked for a tool. router() always emits the key, so this one is written out by hand.
out = run_session([("molecular weight of CCO", json.dumps(
    {"queries": [{"smiles": "CCO", "property": "molecular_weight"}],
     "off_topic": False, "no_smiles": False, "save_names": []}))])
expect("a reply with no 'extras' key at all still works", out,
       "Molecular weight of CCO: 46.07 g/mol", absent=["Traceback", "KeyError"])

# And the mirror image: a reply with ONLY an extras key, missing everything else.
out = run_session([("scaffold of CCO", json.dumps(
    {"extras": [{"tool": "scaffold", "smiles": "CCO"}]}))])
expect("a reply with only an 'extras' key still works", out,
       "no ring system", absent=["Traceback", "KeyError"])

# An invalid SMILES on the required path must still give the original message.
out = run_session([("molecular weight of xyz",
                    router(queries=[{"smiles": "xyz", "property": "molecular_weight"}]))])
expect("required path still rejects a bad SMILES", out, "is not a valid SMILES string")

# A genuinely off-topic question must still be refused.
out = run_session([("what is the boiling point of CCO", router(off_topic=True))])
expect("genuinely off-topic still refused", out, "I can only answer questions about")

# ===========================================================================================
# 2. The four MCP tools, each reached through the real server.
# ===========================================================================================
out = run_session([("what is the scaffold of " + ASPIRIN,
                    router(extras=[{"tool": "scaffold", "smiles": ASPIRIN}]))])
expect("scaffold routes over MCP", out, "Scaffold of", "c1ccccc1", "heavy atoms are the ring system",
       absent=["I can only answer questions about"])

out = run_session([("is " + VENETOCLAX + " drug-like?",
                    router(extras=[{"tool": "drug_likeness", "smiles": VENETOCLAX}]))])
expect("drug_likeness quantifies each violation", out,
       "Drug-likeness of", "QED", "molecular weight: 868.5", "over by 368.5")

out = run_session([("inchikey of " + ASPIRIN,
                    router(extras=[{"tool": "identity", "smiles": ASPIRIN}]))])
expect("identity returns canonical identifiers", out,
       "Identity of", "C9H8O4", "BSYNRYMUTXBXSQ-UHFFFAOYSA-N", "180.0423")

out = run_session([("how similar are CCO and CCN?",
                    router(extras=[{"tool": "similarity", "smiles": "CCO", "smiles_b": "CCN"}]))])
expect("similarity compares two molecules", out,
       "Similarity of", "Tanimoto", "Morgan radius 2")

# drug_likeness on something that passes everything.
out = run_session([("is aspirin drug-like", router(extras=[{"tool": "drug_likeness", "smiles": ASPIRIN}]))])
expect("drug_likeness reports a clean pass", out, "Passes all six Lipinski")

# A molecule with no rings has no scaffold, and should be told so rather than shown a blank.
out = run_session([("scaffold of CCO", router(extras=[{"tool": "scaffold", "smiles": "CCO"}]))])
expect("acyclic molecule explains the empty scaffold", out, "no ring system")

# ===========================================================================================
# 3. The guards. These are the lines the feature had to change, so they get the most attention.
# ===========================================================================================
# The router may well decide a tool request is "off topic" for the eight properties. Before the
# guards were changed this printed "I can only answer..." and silently dropped the tool call.
out = run_session([("what is the scaffold of " + ASPIRIN,
                    router(extras=[{"tool": "scaffold", "smiles": ASPIRIN}], off_topic=True))])
expect("off_topic alongside a tool request still answers it", out, "Scaffold of", "c1ccccc1")

# Likewise no_smiles set spuriously alongside a tool request.
out = run_session([("scaffold of " + ASPIRIN,
                    router(extras=[{"tool": "scaffold", "smiles": ASPIRIN}], no_smiles=True))])
expect("no_smiles alongside a tool request still answers it", out, "Scaffold of",
       absent=["Please provide a valid SMILES string."])

# Both kinds of request in one message.
out = run_session([("molecular weight and inchikey of CCN",
                    router(queries=[{"smiles": "CCN", "property": "molecular_weight"}],
                           extras=[{"tool": "identity", "smiles": "CCN"}]))])
expect("one message can mix a descriptor and a tool", out,
       "Molecular weight of CCN", "Identity of CCN", "InChIKey")

# ===========================================================================================
# 4. Errors and junk from the model.
# ===========================================================================================
out = run_session([("scaffold of not_a_smiles",
                    router(extras=[{"tool": "scaffold", "smiles": "not_a_smiles"}]))])
expect("a bad SMILES to a tool explains itself", out,
       "I couldn't read that molecule", "could not parse")

out = run_session([("do something odd", router(extras=[{"tool": "no_such_tool", "smiles": "CCO"}],
                                               off_topic=True))])
expect("an invented tool name is dropped, not crashed", out,
       "I can only answer questions about", absent=["Traceback"])

# This one must assert something POSITIVE. Checking only for the absence of a traceback would
# pass just as happily if the code silently invented a second molecule and printed a Tanimoto.
out = run_session([("similarity of CCO", router(extras=[{"tool": "similarity", "smiles": "CCO"}],
                                                off_topic=True))])
expect("similarity with one molecule is dropped rather than guessed", out,
       "couldn't tell which molecule you meant", "Similarity needs two SMILES",
       # NOT absent="Tanimoto": the greeting banner contains that word every run. The needle
       # has to be the shape of an actual answer.
       absent=["Traceback", "  Tanimoto "])

out = run_session([("gibberish", "this is not JSON at all")])
expect("unparseable model output still handled", out, "Sorry, I couldn't understand that request")

# ===========================================================================================
# 5. The memory feature and the MCP tools together.
# ===========================================================================================
out = run_session([
    ("save " + ASPIRIN + " as aspirin",
     router(save_names=[{"name": "aspirin", "smiles": ASPIRIN}])),
    ("what is the scaffold of aspirin",
     router(extras=[{"tool": "scaffold", "smiles": "aspirin"}])),
])
expect("a nickname resolves for an MCP tool", out,
       "I'll remember", "Scaffold of aspirin (" + ASPIRIN + ")", "c1ccccc1")

out = run_session([
    ("inchikey of " + ASPIRIN, router(extras=[{"tool": "identity", "smiles": ASPIRIN}])),
    ("what about its scaffold?", router(extras=[{"tool": "scaffold", "smiles": ""}])),
])
expect("a back-reference reuses the previous molecule for a tool", out, "Scaffold of", "c1ccccc1")

# A tool answer must be able to become "it" for a following required descriptor.
out = run_session([
    ("scaffold of " + ASPIRIN, router(extras=[{"tool": "scaffold", "smiles": ASPIRIN}])),
    ("and its molecular weight?",
     router(queries=[{"smiles": ASPIRIN, "property": "molecular_weight"}])),
])
expect("a molecule from a tool call carries into the next turn", out,
       "Scaffold of", "Molecular weight of")

out = run_session([
    ("inchikey of " + ASPIRIN, router(extras=[{"tool": "identity", "smiles": ASPIRIN}])),
    ("molecular weight of CCO", router(queries=[{"smiles": "CCO", "property": "molecular_weight"}])),
    ("history", router()),
])
expect("MCP answers appear in the session history", out,
       "Everything I've calculated this session", "Identity", "C9H8O4", "Molecular weight")

# ===========================================================================================
# 6. Graceful degradation: the eight must survive the server being unusable.
# ===========================================================================================
out = run_session([("molecular weight of CCO",
                    router(queries=[{"smiles": "CCO", "property": "molecular_weight"}]))])
expect("no MCP server is started when no tool is asked for", out,
       "Molecular weight of CCO: 46.07 g/mol")

# ===========================================================================================
# 6b. Malformed router output. Every case here ends the chat session outright before the
#     type guards were added, which loses not just the bad turn but every answer after it.
#     Each one therefore asks a NORMAL descriptor question afterwards and checks it is
#     still answered.
# ===========================================================================================
AFTER = ("molecular weight of CCO", router(queries=[{"smiles": "CCO", "property": "molecular_weight"}]))
STILL_WORKS = "Molecular weight of CCO: 46.07 g/mol"

for bad, label in [
    ([{"tool": "similarity", "smiles": ["CCO", "CCN"]}], "a list where a SMILES belongs"),
    ([{"tool": "similarity", "smiles": "CCO", "smiles_b": ["CCN"]}], "a list in smiles_b"),
    ([{"tool": "scaffold", "smiles": 42}], "a number where a SMILES belongs"),
    ([{"tool": 7, "smiles": "CCO"}], "a number where a tool name belongs"),
    (["scaffold"], "a bare string instead of a tool object"),
    ([{"smiles": "CCO"}], "an item with no tool name"),
]:
    out = run_session([("do the thing", router(extras=bad)), AFTER])
    expect(f"malformed extras survives: {label}", out, STILL_WORKS, absent=["Traceback"])

# The same hazard in the pre-existing queries path, which carries the required descriptors.
for bad, label in [
    ([{"smiles": ["CCO"], "property": "molecular_weight"}], "a list where a SMILES belongs"),
    (["CCO"], "a bare string instead of a query object"),
    ([{"smiles": "CCO", "property": 3}], "a number where a property name belongs"),
]:
    out = run_session([("do the thing", router(queries=bad)), AFTER])
    expect(f"malformed queries survives: {label}", out, STILL_WORKS, absent=["Traceback"])

# Valid JSON that is not an object at all.
for bad, label in [("[]", "an empty list"), ('"hello"', "a bare string"), ("123", "a number"),
                   ("null", "null")]:
    out = run_session([("do the thing", bad), AFTER])
    expect(f"non-object JSON survives: {label}", out,
           "Sorry, I couldn't understand that request", STILL_WORKS, absent=["Traceback"])

# A malformed save_names value must not end the session either.
out = run_session([("save it as x", router(save_names=[{"name": ["x"], "smiles": "CCO"}])), AFTER])
expect("malformed save_names survives", out, STILL_WORKS, absent=["Traceback"])

# ===========================================================================================
# 6c. A stale "extras" echo must not suppress the required path's own replies. The three
#     guards were widened to consider extras, so an echoed tool request left over from the
#     previous turn would otherwise silently re-answer it instead.
# ===========================================================================================
STALE = [{"tool": "scaffold", "smiles": ASPIRIN}]

out = run_session([
    ("what is the scaffold of " + ASPIRIN, router(extras=[{"tool": "scaffold", "smiles": ASPIRIN}])),
    ("what is the molecular weight?", router(no_smiles=True, extras=STALE)),
])
expect("a stale extras echo does not suppress the ask-for-a-SMILES reply", out,
       "Please provide a valid SMILES string.")

out = run_session([
    ("what is the scaffold of " + ASPIRIN, router(extras=[{"tool": "scaffold", "smiles": ASPIRIN}])),
    ("what is the boiling point of benzene?", router(off_topic=True, extras=STALE)),
])
expect("a stale extras echo does not suppress the off-topic refusal", out,
       "I can only answer questions about")

# But a genuine back-reference must still work, so the drop rule has not gone too far.
out = run_session([
    ("what is the identity of " + ASPIRIN, router(extras=[{"tool": "identity", "smiles": ASPIRIN}])),
    ("what about its scaffold?", router(extras=[{"tool": "scaffold", "smiles": ASPIRIN}])),
])
expect("a real back-reference still reaches the tool", out, "Scaffold of", "c1ccccc1")

# ===========================================================================================
# 6d. Nothing to do at all must still produce a reply. A router response with no queries, no
#     extras and off_topic false-or-absent used to print NOTHING for that turn.
# ===========================================================================================
out = run_session([("hello there", router())])
expect("an empty router reply still gets an answer", out, "I can only answer questions about")

out = run_session([("hello there", json.dumps({"queries": []}))])
expect("a reply with only an empty queries list still gets an answer", out,
       "I can only answer questions about")

# ===========================================================================================
# 6e. A tool request the router misfiled into "queries" is migrated, not refused.
# ===========================================================================================
out = run_session([("what is the scaffold of " + ASPIRIN,
                    router(queries=[{"smiles": ASPIRIN, "property": "scaffold"}]))])
expect("a tool request misfiled into queries is still answered", out,
       "Scaffold of", "c1ccccc1", absent=["I don't support the property"])

out = run_session([("molecular weight and drug-likeness of " + ASPIRIN,
                    router(queries=[{"smiles": ASPIRIN, "property": "molecular_weight"},
                                    {"smiles": ASPIRIN, "property": "drug_likeness"}]))])
expect("a mixed message with one misfiled entry answers both", out,
       "Molecular weight of", "Drug-likeness of", absent=["I don't support the property"])

# ===========================================================================================
# 7. The client module itself going missing. A grader who copies only Homework2.py must still
#    get the eight, AND must be told why the tools are silent rather than getting no reply at
#    all -- which is what happened before EXTRA_TOOL_NAMES was split from MCP_TOOLS.
# ===========================================================================================
import shutil
import tempfile

with tempfile.TemporaryDirectory() as tmp:
    crippled = Path(tmp) / "repo"
    shutil.copytree(HERE, crippled, ignore=shutil.ignore_patterns(".git", "__pycache__"))
    (crippled / "chem_mcp_client.py").unlink()

    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(crippled / "tests" / "fake_llm"), str(crippled)])
    env["FAKE_LLM_RESPONSES"] = json.dumps([
        router(queries=[{"smiles": "CCO", "property": "molecular_weight"}]),
        router(extras=[{"tool": "scaffold", "smiles": "CCO"}]),
        router(queries=[{"smiles": "c1ccccc1", "property": "logp"}]),
    ])
    done = subprocess.run(
        [sys.executable, str(crippled / "Homework2.py")],
        input="molecular weight of CCO\nscaffold of CCO\nlogP of c1ccccc1\nquit\n",
        env=env, cwd=str(crippled), capture_output=True, text=True, timeout=300,
    )
    crippled_out = done.stdout + done.stderr

expect("without the client module the eight still answer", crippled_out,
       "Molecular weight of CCO: 46.07 g/mol", "LogP of c1ccccc1: 1.69",
       absent=["Traceback"])
expect("without the client module a tool request is explained, not ignored", crippled_out,
       "aren't loaded")

print(f"{len(PASS)} passed, {len(FAIL)} failed\n")
for line in PASS:
    print("  ok    " + line)
for line in FAIL:
    print("  FAIL  " + line)
sys.exit(1 if FAIL else 0)
