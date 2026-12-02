"""Checks for chem_tools.py, with values verified against independent sources where possible.

Usage: python -I test_chem_tools.py
Exits non-zero if any check fails, so it can gate a commit.
"""
import sys
from pathlib import Path

# -I strips the script's own directory from sys.path; add just that directory back
sys.path.insert(0, str(Path(__file__).resolve().parent))
from chem_tools import InvalidSmiles, drug_likeness, identity, scaffold, similarity

PASS, FAIL = [], []


def check(name, got, want, tol=None):
    ok = (abs(got - want) <= tol) if (tol is not None and isinstance(got, (int, float))) else (got == want)
    (PASS if ok else FAIL).append(f"{name}: got {got!r}" + ("" if ok else f", wanted {want!r}"))


def check_true(name, cond, detail=""):
    (PASS if cond else FAIL).append(f"{name}{(': ' + detail) if detail else ''}")


# --- identity, against values independently confirmed from PubChem ----------------------
asp = identity("CC(=O)Oc1ccccc1C(=O)O")
check("aspirin formula", asp["formula"], "C9H8O4")
check("aspirin InChIKey", asp["inchikey"], "BSYNRYMUTXBXSQ-UHFFFAOYSA-N")
check("aspirin exact mass", asp["exact_mass"], 180.0423, tol=0.001)
check("aspirin heavy atoms", asp["heavy_atoms"], 13)

# canonicalization: two spellings of ethanol must agree
check("ethanol canonical forms agree",
      identity("CCO")["canonical_smiles"], identity("OCC")["canonical_smiles"])
check("ethanol InChIKeys agree", identity("CCO")["inchikey"], identity("OCC")["inchikey"])

# --- drug-likeness ----------------------------------------------------------------------
dl = drug_likeness("CC(=O)Oc1ccccc1C(=O)O")
check("aspirin violations", dl["n_violations"], 0)
check_true("aspirin QED in range", 0 < dl["qed"] < 1, f"qed={dl['qed']}")

# venetoclax: large, lipophilic, should break several bounds (cross-checked against the
# AD201 monograph work, where RDKit gave MW 868.5 and five of six thresholds exceeded)
VEN = ("CC1(CCC(=C(C1)C2=CC=C(C=C2)Cl)CN3CCN(CC3)C4=CC(=C(C=C4)C(=O)NS(=O)(=O)C5=CC(=C(C=C5)"
       "NCC6CCOCC6)[N+](=O)[O-])OC7=CN=C8C(=C7)C=CN8)C")
vd = drug_likeness(VEN)
mw = next(c["value"] for c in vd["checks"] if c["property"] == "molecular weight")
check("venetoclax MW", mw, 868.5, tol=0.2)
check_true("venetoclax breaks several bounds", vd["n_violations"] >= 4,
           f"violations={vd['n_violations']} ({', '.join(vd['violated'])})")
check_true("violations are quantified",
           all(c["exceeded_by"] is not None for c in vd["checks"] if not c["within_limit"]))

# --- scaffold ---------------------------------------------------------------------------
sc = scaffold("CC(=O)Oc1ccccc1C(=O)O")
check("aspirin scaffold", sc["murcko_scaffold"], "c1ccccc1")
check_true("aspirin has a ring system", sc["has_ring_system"])
check_true("side chains accounted for",
           sc["scaffold_heavy_atoms"] + sc["side_chain_heavy_atoms"] == asp["heavy_atoms"],
           f"{sc['scaffold_heavy_atoms']} + {sc['side_chain_heavy_atoms']} vs {asp['heavy_atoms']}")
acyclic = scaffold("CCO")
check_true("acyclic molecule reports no ring system", not acyclic["has_ring_system"])

# --- similarity -------------------------------------------------------------------------
check("identical molecules score 1", similarity("CCO", "CCO")["tanimoto"], 1.0, tol=1e-6)
check("identical molecules read as identical", similarity("CCO", "CCO")["reading"], "identical")
sim = similarity("CC(=O)Oc1ccccc1C(=O)O", "CC(=O)Oc1ccccc1C(=O)OC")
check_true("aspirin vs its methyl ester is similar but not identical",
           0.3 < sim["tanimoto"] < 1.0, f"tanimoto={sim['tanimoto']}")
check_true("symmetric", similarity("CCO", "c1ccccc1")["tanimoto"]
           == similarity("c1ccccc1", "CCO")["tanimoto"])

# --- invalid input, and that the reason is surfaced ---------------------------------------
for bad, label in [("not_a_smiles", "nonsense"), ("c1ccccc", "unclosed ring"),
                   ("C(C)(C)(C)(C)C", "bad valence"), ("", "empty string")]:
    try:
        identity(bad)
        FAIL.append(f"invalid SMILES ({label}) was accepted: {bad!r}")
    except InvalidSmiles as exc:
        check_true(f"invalid SMILES rejected with a reason ({label})",
                   len(str(exc)) > 20, str(exc)[:70])

print(f"{len(PASS)} passed, {len(FAIL)} failed\n")
for line in PASS:
    print("  ok   ", line)
for line in FAIL:
    print("  FAIL ", line)
sys.exit(1 if FAIL else 0)
