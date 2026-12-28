"""Optional common prompt adherence check on warm-up proposal rounds only. No labels."""

from functools import lru_cache


@lru_cache(maxsize=1)
def fragment():
    from rdkit import Chem

    return Chem.MolFromSmiles("c1ccc(cc1)N1CCN(CC1)")


def compliant(text):
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors

    mol = Chem.MolFromSmiles(text)
    return bool(
        mol is not None
        and mol.HasSubstructMatch(fragment())
        and rdMolDescriptors.CalcNumAromaticRings(mol) >= 2
    )


# SOFT2 = 'Question: Design a diverse drug-like arylpiperazine with high predicted activity at the dopamine D2 receptor (DRD2). Incorporate the following fragment into a larger molecule with an additional aromatic ring. Use one valid SMILES string only.\nFragment:\nc1ccc(cc1)N1CCN(CC1)\nAnswer:\n'
SOFT2 = """Question: Design a diverse drug-like arylpiperazine with high predicted activity at the dopamine D2 receptor (DRD2). Extend the following fragment into a complete molecule. Use one valid SMILES string only.
Fragment:
c1ccc(cc1)N1CCN(CC1)
Answer:
"""
SOFT2 = """Question: Propose a distinct, closely related analog of the following molecular scaffold with higher predicted activity against the dopamine D2 receptor (DRD2). Extend the scaffold. Use one valid SMILES string only.
Scaffold:
c1ccc(N2CCNCC2)cc1
Answer:
"""


def choose(points, ucb, flags, step, old_index, forced, priority_rounds):
    """Use the only test slot first, then filter and rank without oracle access."""
    if forced:
        return len(points) - 1, None
    matches = None
    if flags["STRUCT_PRIORITY"] and step <= priority_rounds:
        matches = [i for i, x in enumerate(points) if compliant(x)]
    eligible = matches or range(len(points))
    if flags["UCB_TOP"]:
        return max(eligible, key=ucb.__getitem__), matches
    # Original E0 uses the first valid point. Original two-branch E3 chooses a
    # branch by share then its first point. Do not starve the guided branch.
    if old_index in eligible:
        return old_index, matches
    return eligible[0], matches
