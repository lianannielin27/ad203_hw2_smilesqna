"""MCP server exposing chemistry tools beyond the eight required descriptors.

DRAFT for Faris Raza's part of AD203 Homework 2 (group 2) — the second additional feature.

Written against the pinned SDK, mcp==2.3.0: `from mcp.server import MCPServer` with an `@mcp.tool()`
decorator. Confirmed against the installed package on 2026-12-01 — `mcp.server` exports `MCPServer`,
and there is no `mcp.server.fastmcp` module at all, so the widely-blogged 1.x `FastMCP` import would
fail here.

Run it standalone:
    python chem_mcp_server.py            # speaks MCP over stdio

TESTED, 2026-12-01, in the pinned environment:
  - test_chem_tools.py  23/23  the chemistry, with no MCP dependency
  - test_mcp_e2e.py     37/37  the live stdio transport: handshake, tool registration, the schemas
                               generated from the type hints below, every tool called over the wire,
                               and the error paths
Re-run both with:
    conda run -n cdd203-hw2 python -I test_chem_tools.py
    conda run -n cdd203-hw2 python -I test_mcp_e2e.py

NOT WIRED IN: this server runs and answers correctly, but nothing in the group's Homework2 app opens
an MCP client to it, so the agent cannot reach these four tools yet. That client is the remaining
work before the feature can be demonstrated through the chatbot.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mcp.server import MCPServer

import chem_tools
from chem_tools import InvalidSmiles

mcp = MCPServer("chem-extras")


def _or_error(fn, *args):
    """Call a chem_tools function, turning a parse failure into a structured, explainable result.

    The agent gets RDKit's own reason rather than a bare failure, which is what lets it tell the
    user *why* a SMILES was rejected instead of only that it was.
    """
    try:
        return {"ok": True, "result": fn(*args)}
    except InvalidSmiles as exc:
        return {"ok": False, "error": "invalid_smiles", "reason": str(exc)}


@mcp.tool()
def drug_likeness(smiles: str) -> dict:
    """Score a molecule for oral drug-likeness.

    Returns the QED score (0-1) plus each Lipinski rule-of-5 and Veber bound, marking which are
    exceeded and by how much. Use for questions like "is this drug-like", "does it pass the rule
    of 5", or "how far outside the rule of 5 is it".
    """
    return _or_error(chem_tools.drug_likeness, smiles)


@mcp.tool()
def identity(smiles: str) -> dict:
    """Canonical identifiers for a molecule.

    Returns canonical SMILES, InChIKey, molecular formula, exact mass and heavy-atom count. Use for
    "what is this molecule", "what is its formula", or "are these two SMILES the same compound" —
    comparing the InChIKeys answers the last one, which the eight descriptors cannot.
    """
    return _or_error(chem_tools.identity, smiles)


@mcp.tool()
def scaffold(smiles: str) -> dict:
    """The Bemis-Murcko scaffold: ring systems and linkers, side chains stripped.

    Use for "what is the core of this molecule" or "what scaffold is this built on".
    """
    return _or_error(chem_tools.scaffold, smiles)


@mcp.tool()
def similarity(smiles_a: str, smiles_b: str) -> dict:
    """Tanimoto similarity between two molecules, on Morgan fingerprints (radius 2, 2048 bits).

    Use for "how similar are these two molecules" or "is A related to B". Needs two SMILES.
    """
    return _or_error(chem_tools.similarity, smiles_a, smiles_b)


# ---------------------------------------------------------------------------------------
# Extra credit: the eight required RDKit descriptors, served over MCP too. Each tool name is
# the router's property key, so Homework2.py calls `mcp_tools.call(property_name, smiles=...)`.
# Each returns {"ok": True, "result": {"smiles", "property", "value"}}, or the same
# invalid_smiles error as the tools above.
# ---------------------------------------------------------------------------------------
@mcp.tool()
def molecular_weight(smiles: str) -> dict:
    """Average molecular weight in g/mol (RDKit Descriptors.MolWt)."""
    return _or_error(chem_tools.descriptor, "molecular_weight", smiles)


@mcp.tool()
def logp(smiles: str) -> dict:
    """Wildman-Crippen logP, a measure of lipophilicity / hydrophobicity (RDKit Crippen.MolLogP)."""
    return _or_error(chem_tools.descriptor, "logp", smiles)


@mcp.tool()
def tpsa(smiles: str) -> dict:
    """Topological polar surface area in square angstroms (RDKit rdMolDescriptors.CalcTPSA)."""
    return _or_error(chem_tools.descriptor, "tpsa", smiles)


@mcp.tool()
def h_bond_donors(smiles: str) -> dict:
    """Number of hydrogen bond donors (RDKit Lipinski.NumHDonors)."""
    return _or_error(chem_tools.descriptor, "h_bond_donors", smiles)


@mcp.tool()
def h_bond_acceptors(smiles: str) -> dict:
    """Number of hydrogen bond acceptors (RDKit Lipinski.NumHAcceptors)."""
    return _or_error(chem_tools.descriptor, "h_bond_acceptors", smiles)


@mcp.tool()
def rotatable_bonds(smiles: str) -> dict:
    """Number of rotatable bonds (RDKit Lipinski.NumRotatableBonds)."""
    return _or_error(chem_tools.descriptor, "rotatable_bonds", smiles)


@mcp.tool()
def num_rings(smiles: str) -> dict:
    """Total number of rings (RDKit Lipinski.RingCount)."""
    return _or_error(chem_tools.descriptor, "num_rings", smiles)


@mcp.tool()
def num_aromatic_rings(smiles: str) -> dict:
    """Number of aromatic rings (RDKit Lipinski.NumAromaticRings)."""
    return _or_error(chem_tools.descriptor, "num_aromatic_rings", smiles)


if __name__ == "__main__":
    mcp.run()
