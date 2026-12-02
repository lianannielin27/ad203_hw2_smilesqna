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

# ===========================================================================================
# 8. Extra credit (a): the eight required descriptors go over MCP.
# ===========================================================================================
def run_in_copy(edit, turns):
    """Run the app in a throwaway copy of the repo after `edit(copy_dir)` has changed it."""
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / "repo"
        shutil.copytree(HERE, copy, ignore=shutil.ignore_patterns(".git", "__pycache__"))
        edit(copy)
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join([str(copy / "tests" / "fake_llm"), str(copy)])
        env["FAKE_LLM_RESPONSES"] = json.dumps([reply for _, reply in turns])
        done = subprocess.run(
            [sys.executable, str(copy / "Homework2.py")],
            input="".join(f"{p}\n" for p, _ in turns) + "quit\n",
            env=env, cwd=str(copy), capture_output=True, text=True, timeout=300)
        return done.stdout + done.stderr


MW_CCO = ("molecular weight of CCO", router(queries=[{"smiles": "CCO", "property": "molecular_weight"}]))

out = run_session([MW_CCO])
expect("the MCP server is connected at launch with all 12 tools", out,
       "RDKit tools connected over MCP: 12 tools", "Molecular weight of CCO: 46.07 g/mol")


# Proof the value really comes from the server: sabotage the SERVER's molecular weight only.
# If Homework2.py were still computing it in-process, the answer would stay 46.07.
def sabotage_server(copy):
    path = copy / "chem_tools.py"
    path.write_text(path.read_text().replace('"molecular_weight": Descriptors.MolWt,',
                                             '"molecular_weight": lambda m: 999.0,'))


out = run_in_copy(sabotage_server, [MW_CCO])
expect("the required descriptors are computed by the MCP server", out,
       "Molecular weight of CCO: 999.00 g/mol")

# Without the server script, the eight fall back to in-process RDKit with the same answer.
out = run_in_copy(lambda copy: (copy / "chem_mcp_server.py").unlink(), [
    MW_CCO,
    ("logP of C1CC", router(queries=[{"smiles": "C1CC", "property": "logp"}])),
])
expect("without the MCP server the eight fall back to in-process RDKit", out,
       "computing the eight properties with RDKit in-process instead",
       "Molecular weight of CCO: 46.07 g/mol", "'C1CC' is not a valid SMILES string.",
       absent=["Traceback"])

# An invalid SMILES rejected BY THE SERVER still gives the original message.
out = run_session([("logP of C1CC", router(queries=[{"smiles": "C1CC", "property": "logp"}]))])
expect("an invalid SMILES over MCP gives the original message", out,
       "'C1CC' is not a valid SMILES string. Please provide a valid SMILES string.")

# All eight over MCP give the same values as in-process RDKit.
PROPS = ["molecular_weight", "logp", "tpsa", "h_bond_donors", "h_bond_acceptors",
         "rotatable_bonds", "num_rings", "num_aromatic_rings"]
all_eight = [("all of " + ASPIRIN, router(queries=[{"smiles": ASPIRIN, "property": p} for p in PROPS]))]
out = run_session(all_eight)
expect("all eight descriptors over MCP", out,
       "Molecular weight of CC(=O)Oc1ccccc1C(=O)O: 180.16 g/mol", "LogP of CC(=O)Oc1ccccc1C(=O)O: 1.31",
       "TPSA of CC(=O)Oc1ccccc1C(=O)O: 63.60 Å²", "Hydrogen bond donors of CC(=O)Oc1ccccc1C(=O)O: 1",
       "Hydrogen bond acceptors of CC(=O)Oc1ccccc1C(=O)O: 3", "Rotatable bonds of CC(=O)Oc1ccccc1C(=O)O: 2",
       "Number of rings of CC(=O)Oc1ccccc1C(=O)O: 1", "Number of aromatic rings of CC(=O)Oc1ccccc1C(=O)O: 1")
fallback = run_in_copy(lambda copy: (copy / "chem_mcp_server.py").unlink(), all_eight)
mcp_lines = [l for l in out.splitlines() if " of CC(=O)Oc1ccccc1C(=O)O: " in l]
fallback_lines = [l for l in fallback.splitlines() if " of CC(=O)Oc1ccccc1C(=O)O: " in l]
(PASS if mcp_lines == fallback_lines and len(mcp_lines) == 8 else FAIL).append(
    f"MCP and in-process answers are identical for all eight: {len(mcp_lines)} lines compared")


# ===========================================================================================
# 9. Extra credit (b): tone matching. The answer body must never change; only the lines around it.
# ===========================================================================================
def run_with_openers(turns, openers):
    old = os.environ.get("FAKE_LLM_OPENERS")
    os.environ["FAKE_LLM_OPENERS"] = json.dumps(openers)
    try:
        return run_session(turns)
    finally:
        if old is None:
            del os.environ["FAKE_LLM_OPENERS"]
        else:
            os.environ["FAKE_LLM_OPENERS"] = old


RINGS = router(queries=[{"smiles": "c1ccc2ccccc2c1", "property": "num_rings"}])

out = run_with_openers([("yo bro how many rings does c1ccc2ccccc2c1 got lol", RINGS)],
                       ["yo dude, gotchu on this one lol"])
expect("casual user: LLM opener + casual closer, body unchanged", out,
       "yo dude, gotchu on this one lol\nNumber of rings of c1ccc2ccccc2c1: 2\nlmk if u need anything else!")

out = run_with_openers([("yo bro how many rings does c1ccc2ccccc2c1 got lol", RINGS)],
                       ["yo, it has 2 rings lol"])
expect("an opener containing a number is rejected for the fixed casual line", out,
       "hey! here's what i got:\nNumber of rings of c1ccc2ccccc2c1: 2", absent=["it has 2 rings"])

out = run_with_openers([("yo bro how many rings does c1ccc2ccccc2c1 got lol", RINGS)],
                       ["how many rings does it have"])
expect("an opener that parrots the user is rejected", out,
       "hey! here's what i got:", absent=["how many rings does it have"])

out = run_with_openers([("yo bro how many rings does c1ccc2ccccc2c1 got lol", RINGS)],
                       ["sure c1ccc2ccccc2c1 coming up"])
expect("an opener containing the user's SMILES is rejected", out,
       "hey! here's what i got:", absent=["sure c1ccc2ccccc2c1 coming up"])

# Seen with the real model on the assignment's 4th example: an opener that casts doubt on the answer.
out = run_with_openers([("yo bro how many rings does c1ccc2ccccc2c1 got lol", RINGS)],
                       ["here you go, but i’m not sure about the rings part!!!"])
expect("an opener that hedges about a computed answer is rejected", out,
       "hey! here's what i got:", absent=["not sure"])

out = run_with_openers([("Good afternoon. I would be most grateful if you could provide the TPSA of "
                         "CC(=O)Nc1ccc(O)cc1.",
                         router(queries=[{"smiles": "CC(=O)Nc1ccc(O)cc1", "property": "tpsa"}]))],
                       ["Good afternoon, it would be my pleasure to assist you."])
expect("polite user: polite opener and closer", out,
       "Good afternoon, it would be my pleasure to assist you.\nTPSA of CC(=O)Nc1ccc(O)cc1: 49.33 Å²\n"
       "Happy to help. Please let me know if you would like anything else.")

out = run_with_openers([("OMG what is the logP of c1ccccc1!!!",
                         router(queries=[{"smiles": "c1ccccc1", "property": "logp"}]))], [])
expect("excited user, no LLM opener: fixed excited lines", out,
       "Ooh, fun one!! Here you go:\nLogP of c1ccccc1: 1.69\nHope that helps!!")

out = run_with_openers([("ugh seriously, just the MW of CCO already",
                         router(queries=[{"smiles": "CCO", "property": "molecular_weight"}]))], [])
expect("frustrated user gets an apologetic wrapper", out,
       "Sorry for the hassle. Here are the numbers:\nMolecular weight of CCO: 46.07 g/mol\n"
       "Let me know if anything still looks off.")

out = run_with_openers([("yo whats the boiling point of CCO lol", router(off_topic=True))],
                       ["ah my bad bro, that's not my thing"])
expect("casual refusal: apology in their style, refusal text unchanged, no closer", out,
       "ah my bad bro, that's not my thing\nI can only answer questions about molecular weight",
       absent=["lmk if u need anything else!"])

out = run_with_openers([("Could you please tell me the melting point of aspirin?", router(off_topic=True))], [])
expect("polite refusal falls back to a polite apology", out,
       "I'm very sorry about this.\nI can only answer questions about")

out = run_with_openers([("hey whats the mw lol", router(no_smiles=True))], [])
expect("missing SMILES keeps its message under a casual apology", out,
       "hmm, my bad!\nPlease provide a valid SMILES string.")

# The four example prompts from the assignment: whatever the wrapper, the answer is identical.
EXAMPLE = router(queries=[{"smiles": "CCO", "property": "molecular_weight"},
                          {"smiles": "c1ccccc1", "property": "logp"}])
BODY = "Molecular weight of CCO: 46.07 g/mol\nLogP of c1ccccc1: 1.69"
for text in ["Calculate the molecular weight of CCO and logP of c1ccccc1.",
             "Do you happen to know the molecular weight of CCO and the logP of c1ccccc1?",
             "Please, tell me: mol. weight of CCO. Also, I'd like to know the lipophilicity of c1ccccc1.",
             "what is molecular wght of CCO………………….and lphilicity of::: c1ccccc1??????!!!!!!!"]:
    out = run_with_openers([(text, EXAMPLE)], [])
    expect(f"assignment example keeps the identical answer body: {text[:40]}", out, BODY)

# Seen with the real model: "CCO………….and" is one whitespace token, which once hid the SMILES and
# made this all-lowercase writer look mixed-case, so the wrapper was not lowercased.
out = run_with_openers([("what is molecular wght of CCO………………….and lphilicity of::: c1ccccc1??????!!!!!!!",
                         EXAMPLE)], [])
expect("an all-lowercase writer gets lowercase wrapping despite glued-on SMILES", out,
       "ooh, fun one!! here you go:\n" + BODY + "\nhope that helps!!")

# Neutral and terse prompts are untouched: no opener call, no extra lines.
out = run_with_openers([("What is the molecular weight of CCO?",
                         router(queries=[{"smiles": "CCO", "property": "molecular_weight"}]))],
                       ["THIS OPENER MUST NOT APPEAR"])
expect("neutral prompt gets the plain answer only", out,
       "): Molecular weight of CCO: 46.07 g/mol\n", absent=["THIS OPENER MUST NOT APPEAR"])

# Tone wrapping composes with memory and the MCP tools, and with session commands.
out = run_with_openers([
    ("yo whats the logp of CCO lol", router(queries=[{"smiles": "CCO", "property": "logp"}])),
    ("yo how about for CCN lol", router(queries=[{"smiles": "CCN", "property": "logp"}])),
    ("yo is CC(=O)Oc1ccccc1C(=O)O druglike lol", router(extras=[{"tool": "drug_likeness", "smiles": ASPIRIN}])),
    ("history", router()),  # last: a session command never consumes its canned reply
], [])
expect("tone composes with memory, history and the MCP extras", out,
       "LogP of CCO: -0.00", "Everything I've calculated this session", "LogP of CCN: -0.03",
       "Drug-likeness of", "lmk if u need anything else!", absent=["Traceback"])

print(f"{len(PASS)} passed, {len(FAIL)} failed\n")
for line in PASS:
    print("  ok    " + line)
for line in FAIL:
    print("  FAIL  " + line)
sys.exit(1 if FAIL else 0)
