"""Chemistry tools beyond the eight required descriptors.

DRAFT for Faris Raza's part of AD203 Homework 2 (group 2). Pure RDKit, no MCP dependency, so the
logic can be tested on its own; `chem_mcp_server.py` exposes these same functions over MCP.

Every function takes SMILES and returns a plain dict, so the agent layer can format the reply
however it likes and the MCP layer can serialize it without conversion.

Extra credit (MCP for the required RDKit calls): the eight required descriptors are also here, at
the bottom of the file, so that chem_mcp_server.py can serve them over MCP as well. They use exactly
the same RDKit calls as `property_tools` in Homework2.py, which stays in place as the agent's
in-process fallback if the MCP server cannot start.
"""
from __future__ import annotations

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Crippen, DataStructs, Descriptors, Lipinski, QED, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

# RDKit prints parse failures to stderr; we surface them ourselves instead.
RDLogger.DisableLog("rdApp.*")

__all__ = ["parse", "drug_likeness", "identity", "scaffold", "similarity", "TOOL_SPECS",
           "DESCRIPTORS", "descriptor"]


class InvalidSmiles(ValueError):
    """Raised when RDKit cannot parse a SMILES string, carrying RDKit's own reason."""


def parse(smiles: str) -> Chem.Mol:
    """Parse SMILES, or raise InvalidSmiles with the reason RDKit gave.

    Returning RDKit's own diagnosis (rather than a bare "invalid") is what lets the agent tell the
    user *why* a string failed - an unclosed ring, a bad valence - instead of only that it did.
    """
    if not isinstance(smiles, str) or not smiles.strip():
        raise InvalidSmiles("no SMILES string was provided")
    mol = Chem.MolFromSmiles(smiles.strip(), sanitize=False)
    if mol is None:
        raise InvalidSmiles(f"RDKit could not parse {smiles.strip()!r} at all")
    try:
        Chem.SanitizeMol(mol)
    except Exception as exc:                       # RDKit raises several distinct types here
        raise InvalidSmiles(f"{smiles.strip()!r} parses but fails chemistry checks: {exc}") from exc
    return mol


# --- the four added tools --------------------------------------------------------------

#: Rule-of-5 and Veber bounds, as (label, getter, limit, comparison).
_RULES = [
    ("molecular weight", lambda m: round(Descriptors.MolWt(m), 1), 500, "<="),
    ("cLogP", lambda m: round(Descriptors.MolLogP(m), 2), 5, "<="),
    ("H-bond donors", Lipinski.NumHDonors, 5, "<="),
    ("H-bond acceptors", Lipinski.NumHAcceptors, 10, "<="),
    ("TPSA", lambda m: round(Descriptors.TPSA(m), 1), 140, "<="),
    ("rotatable bonds", Lipinski.NumRotatableBonds, 10, "<="),
]


def drug_likeness(smiles: str) -> dict:
    """Score a molecule for oral drug-likeness: QED, plus which Lipinski/Veber bounds it breaks.

    QED is RDKit's quantitative estimate of drug-likeness, 0 to 1. The rule-of-5 and Veber bounds
    are reported individually with the amount by which each is exceeded, because "fails the rule of
    5" is far less useful to a chemist than "fails on molecular weight by 368 Da".
    """
    mol = parse(smiles)
    checks, failed = [], []
    for label, getter, limit, _cmp in _RULES:
        value = getter(mol)
        ok = value <= limit
        checks.append({"property": label, "value": value, "limit": limit, "within_limit": ok,
                       "exceeded_by": None if ok else round(value - limit, 2)})
        if not ok:
            failed.append(label)
    return {
        "smiles": Chem.MolToSmiles(mol),
        "qed": round(QED.qed(mol), 4),
        "checks": checks,
        "n_violations": len(failed),
        "violated": failed,
        "verdict": ("passes the rule of 5 and the Veber bounds" if not failed
                    else f"breaks {len(failed)} of {len(_RULES)} bounds: " + ", ".join(failed)),
    }


def identity(smiles: str) -> dict:
    """Canonical identifiers for a molecule: canonical SMILES, InChIKey, formula, exact mass.

    This is what answers "are these two strings the same molecule?", which the eight descriptors
    cannot: two different SMILES for one compound give identical descriptors but look unrelated
    until you canonicalize them.
    """
    mol = parse(smiles)
    return {
        "input": smiles.strip(),
        "canonical_smiles": Chem.MolToSmiles(mol),
        "inchikey": Chem.MolToInchiKey(mol),
        "formula": rdMolDescriptors.CalcMolFormula(mol),
        "exact_mass": round(Descriptors.ExactMolWt(mol), 4),
        "heavy_atoms": mol.GetNumHeavyAtoms(),
    }


def scaffold(smiles: str) -> dict:
    """The Bemis-Murcko scaffold: the ring systems and linkers, with side chains stripped.

    Useful for "what is the core of this molecule" and for grouping a series by shared framework.
    """
    mol = parse(smiles)
    core = MurckoScaffold.GetScaffoldForMol(mol)
    core_smiles = Chem.MolToSmiles(core)
    return {
        "smiles": Chem.MolToSmiles(mol),
        "murcko_scaffold": core_smiles or "(none: no ring system)",
        "scaffold_heavy_atoms": core.GetNumHeavyAtoms(),
        "side_chain_heavy_atoms": mol.GetNumHeavyAtoms() - core.GetNumHeavyAtoms(),
        "has_ring_system": core.GetNumHeavyAtoms() > 0,
    }


def similarity(smiles_a: str, smiles_b: str, radius: int = 2, n_bits: int = 2048) -> dict:
    """Tanimoto similarity between two molecules on Morgan fingerprints.

    Answers "how close is this to that", which no single-molecule descriptor can.
    """
    mol_a, mol_b = parse(smiles_a), parse(smiles_b)
    fp_a = AllChem.GetMorganFingerprintAsBitVect(mol_a, radius, nBits=n_bits)
    fp_b = AllChem.GetMorganFingerprintAsBitVect(mol_b, radius, nBits=n_bits)
    t = DataStructs.TanimotoSimilarity(fp_a, fp_b)
    return {
        "a": Chem.MolToSmiles(mol_a),
        "b": Chem.MolToSmiles(mol_b),
        "tanimoto": round(t, 4),
        "fingerprint": f"Morgan radius {radius}, {n_bits} bits",
        "reading": ("identical" if t >= 0.999 else
                    "closely related" if t >= 0.7 else
                    "share a common core" if t >= 0.4 else
                    "largely unrelated"),
    }


#: What the MCP layer advertises, and what the agent's router can match against.
TOOL_SPECS = {
    "drug_likeness": "QED score plus Lipinski rule-of-5 and Veber bounds, with each violation quantified",
    "identity": "canonical SMILES, InChIKey, molecular formula and exact mass for one molecule",
    "scaffold": "Bemis-Murcko scaffold: the ring system with side chains removed",
    "similarity": "Tanimoto similarity between two molecules on Morgan fingerprints",
}


# --- extra credit: the eight required descriptors, for the MCP server --------------------
# Keys are the router's property keys, so the agent can use a router key directly as the MCP tool
# name. The RDKit calls are the same ones Homework2.py's `property_tools` uses.
DESCRIPTORS = {
    "molecular_weight": Descriptors.MolWt,
    "logp": Crippen.MolLogP,
    "tpsa": rdMolDescriptors.CalcTPSA,
    "h_bond_donors": Lipinski.NumHDonors,
    "h_bond_acceptors": Lipinski.NumHAcceptors,
    "rotatable_bonds": Lipinski.NumRotatableBonds,
    "num_rings": Lipinski.RingCount,
    "num_aromatic_rings": Lipinski.NumAromaticRings,
}


def descriptor(name: str, smiles: str) -> dict:
    """Compute one of the eight required descriptors. Raises InvalidSmiles for a bad SMILES.

    The value is returned unrounded; the agent formats it, exactly as it does in-process.
    """
    return {"smiles": smiles.strip(), "property": name, "value": DESCRIPTORS[name](parse(smiles))}


# --- extra credit: the eight required descriptors, for the MCP server --------------------
# Keys are the router's property keys, so the agent can use a router key directly as the MCP tool
# name. The RDKit calls are the same ones Homework2.py's `property_tools` uses.
DESCRIPTORS = {
    "molecular_weight": Descriptors.MolWt,
    "logp": Crippen.MolLogP,
    "tpsa": rdMolDescriptors.CalcTPSA,
    "h_bond_donors": Lipinski.NumHDonors,
    "h_bond_acceptors": Lipinski.NumHAcceptors,
    "rotatable_bonds": Lipinski.NumRotatableBonds,
    "num_rings": Lipinski.RingCount,
    "num_aromatic_rings": Lipinski.NumAromaticRings,
}


def descriptor(name: str, smiles: str) -> dict:
    """Compute one of the eight required descriptors. Raises InvalidSmiles for a bad SMILES.

    The value is returned unrounded; the agent formats it, exactly as it does in-process.
    """
    return {"smiles": smiles.strip(), "property": name, "value": DESCRIPTORS[name](parse(smiles))}
