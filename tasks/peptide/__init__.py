"""Peptide-AMP task entry."""

from types import SimpleNamespace
from pathlib import Path
from .benchmark import Oracle
from .grammar import OutlinesPeptideGrammar, PeptideGrammar
from .policy import E0Policy, Policy

DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "peptide_reference.csv"


def build_task(tiny=False):
    oracle = Oracle(DATA_PATH, tiny=tiny)

    def make_grammar(lm):
        if not lm.cfg["tiny"] and lm.aligned.get("outlines", True):
            return OutlinesPeptideGrammar(lm)
        return PeptideGrammar(lm)

    def make_policy(method, improvement_cfg, arm, seed, path):
        if method == "E0":
            return E0Policy(improvement_cfg)
        return Policy(improvement_cfg, arm, seed, path)

    return SimpleNamespace(
        name="peptide",
        title="Peptide design  ·  Peptide-AMP",
        oracle=oracle,
        make_grammar=make_grammar,
        make_policy=make_policy,
    )
