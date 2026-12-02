"""End-to-end test of chem_mcp_server.py over a real stdio MCP connection.

Launches the server as a subprocess exactly the way a host application would, then lists and calls
every tool. This is the layer test_chem_tools.py cannot reach: it covers the transport, the tool
registration, the schemas generated from the type hints, and the error paths.

    conda run -n cdd203-hw2 python -I test_mcp_e2e.py

Exits non-zero on any failure.

Assertions are written against the observed behaviour of the pinned SDK (mcp==2.3.0), whose model
fields are snake_case (`input_schema`, `is_error`) -- NOT the camelCase (`inputSchema`, `isError`)
used in the 1.x docs and in most blog posts. Tool results arrive as JSON text in content[0].text;
`structured_content` is None because a bare `-> dict` annotation gives the SDK no output schema to
build from.
"""
import asyncio
import json
import sys
from pathlib import Path

from mcp import Client, StdioServerParameters

SERVER = str(Path(__file__).resolve().parent / "chem_mcp_server.py")
VENETOCLAX = ("CC1(CCC(=C(C1)C2=CC=C(C=C2)Cl)CN3CCN(CC3)C4=CC(=C(C=C4)C(=O)NS(=O)(=O)C5=CC(=C(C=C5)"
              "NCC6CCOCC6)[N+](=O)[O-])OC7=CN=C8C(=C7)C=CN8)C")
ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"

PASS, FAIL = [], []


def check(name, got, want, tol=None):
    ok = (abs(got - want) <= tol) if (tol is not None and isinstance(got, (int, float))) else (got == want)
    (PASS if ok else FAIL).append(f"{name}: got {got!r}" + ("" if ok else f", wanted {want!r}"))


def check_true(name, cond, detail=""):
    (PASS if cond else FAIL).append(f"{name}{(': ' + detail) if detail else ''}")


def payload(result):
    """The tool's return value, which the SDK serialises as JSON text in the first content block."""
    return json.loads(result.content[0].text)


async def main():
    async with Client(StdioServerParameters(command=sys.executable, args=[SERVER])) as c:
        # --- handshake and registration ---------------------------------------------------
        check("server name", c.server_info.name, "chem-extras")
        tools = {t.name: t for t in (await c.list_tools()).tools}
        descriptor_tools = ["molecular_weight", "logp", "tpsa", "h_bond_donors", "h_bond_acceptors",
                            "rotatable_bonds", "num_rings", "num_aromatic_rings"]
        check("tool names", sorted(tools),
              sorted(["drug_likeness", "identity", "scaffold", "similarity"] + descriptor_tools))
        for name in descriptor_tools:
            check(f"{name} required args", tools[name].input_schema["required"], ["smiles"])

        # --- extra credit: the eight required descriptors, over the wire -------------------
        want = {"molecular_weight": 180.159, "logp": 1.3101, "tpsa": 63.6, "h_bond_donors": 1,
                "h_bond_acceptors": 3, "rotatable_bonds": 2, "num_rings": 1, "num_aromatic_rings": 1}
        for name, value in want.items():
            body = payload(await c.call_tool(name, {"smiles": ASPIRIN}))
            check(f"aspirin {name} over MCP", body["result"]["value"], value, tol=0.001)
        bad = payload(await c.call_tool("logp", {"smiles": "C1CC"}))
        check("descriptor tool rejects an invalid SMILES", bad.get("error"), "invalid_smiles")
        for name in ("drug_likeness", "identity", "scaffold"):
            check(f"{name} required args", tools[name].input_schema["required"], ["smiles"])
        check("similarity required args", tools["similarity"].input_schema["required"],
              ["smiles_a", "smiles_b"])
        for name, t in tools.items():
            # The docstring is what the model reads when choosing a tool, so an empty one is a bug.
            check_true(f"{name} has a description", bool((t.description or "").strip()),
                       (t.description or "").split("\n")[0][:60])

        # --- every tool, over the wire ----------------------------------------------------
        ident = payload(await c.call_tool("identity", {"smiles": ASPIRIN}))
        check("identity ok", ident["ok"], True)
        check("identity inchikey", ident["result"]["inchikey"], "BSYNRYMUTXBXSQ-UHFFFAOYSA-N")
        check("identity formula", ident["result"]["formula"], "C9H8O4")

        same_a = payload(await c.call_tool("identity", {"smiles": "CCO"}))["result"]["inchikey"]
        same_b = payload(await c.call_tool("identity", {"smiles": "OCC"}))["result"]["inchikey"]
        check("two spellings of ethanol give one InChIKey", same_a, same_b)

        dl = payload(await c.call_tool("drug_likeness", {"smiles": ASPIRIN}))
        check("aspirin violations", dl["result"]["n_violations"], 0)
        check_true("aspirin QED in range", 0 < dl["result"]["qed"] < 1, f"qed={dl['result']['qed']}")

        vd = payload(await c.call_tool("drug_likeness", {"smiles": VENETOCLAX}))["result"]
        check_true("venetoclax breaks several bounds", vd["n_violations"] >= 4,
                   f"violations={vd['n_violations']}")

        sc = payload(await c.call_tool("scaffold", {"smiles": ASPIRIN}))
        check("aspirin scaffold", sc["result"]["murcko_scaffold"], "c1ccccc1")

        sim = payload(await c.call_tool("similarity", {"smiles_a": "CCO", "smiles_b": "CCO"}))
        check("identical molecules score 1", sim["result"]["tanimoto"], 1.0, tol=1e-6)
        sim2 = payload(await c.call_tool("similarity",
                                         {"smiles_a": ASPIRIN, "smiles_b": ASPIRIN + "C"}))
        check_true("aspirin vs its methyl ester is similar, not identical",
                   0.3 < sim2["result"]["tanimoto"] < 1.0, f"tanimoto={sim2['result']['tanimoto']}")

        # --- error paths ------------------------------------------------------------------
        # A bad SMILES is a successful call reporting a chemistry problem, not a transport error:
        # the agent needs the reason so it can tell the user what was wrong with their input.
        for bad, label in [("not_a_smiles", "nonsense"), ("c1ccccc", "unclosed ring"),
                           ("C(C)(C)(C)(C)C", "bad valence"), ("", "empty string")]:
            res = await c.call_tool("identity", {"smiles": bad})
            body = payload(res)
            check_true(f"invalid SMILES is not a transport error ({label})", res.is_error is False)
            check("  ok flag is False", body["ok"], False)
            check("  error is tagged", body["error"], "invalid_smiles")
            check_true(f"  reason is specific ({label})", len(body.get("reason", "")) > 20,
                       body.get("reason", "")[:60])

        # A missing argument IS a protocol-level error. The SDK also logs one line to the
        # server's stderr here ("Tool 'identity' rejected arguments: ['smiles']"); that is the
        # SDK's own validation log, not a fault in this server, and normal calls are silent.
        missing = await c.call_tool("identity", {})
        check_true("missing argument is a tool error", missing.is_error is True)

    print(f"{len(PASS)} passed, {len(FAIL)} failed\n")
    for line in PASS:
        print("  ok   ", line)
    for line in FAIL:
        print("  FAIL ", line)
    return 1 if FAIL else 0


sys.exit(asyncio.run(main()))
