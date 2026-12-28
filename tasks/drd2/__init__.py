"""SMILES-DRD2 task entry."""

from types import SimpleNamespace
from pathlib import Path
from .benchmark import Oracle
from .grammar import SmilesGrammar
from .policy import E0Policy, Policy

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
REF_PATH = DATA_DIR / "drd2_reference.csv"
MODEL_PATH = DATA_DIR / "drd2_current.pkl"


def build_task(tiny=False, cfg=None):
    from config import DRD2_DOMAIN

    domain = dict((cfg or {}).get("drd2_domain", DRD2_DOMAIN))
    if (
        any(
            type(domain[k]) is not int or domain[k] < 1
            for k in ("min_heavy", "max_heavy", "min_rings", "exclude_chain_at", "max_chars", "max_tokens")
        )
        or domain["min_heavy"] > domain["max_heavy"]
        or domain["max_chars"] > 120
    ):
        raise ValueError("Invalid DRD2_DOMAIN in config.py")
    oracle = Oracle(REF_PATH, MODEL_PATH, tiny=tiny, domain=domain)

    def make_grammar(lm):
        return SmilesGrammar(lm, oracle)

    def make_policy(method, improvement_cfg, arm, seed, path):
        if method == "E0":
            return E0Policy(improvement_cfg, domain)
        return Policy(improvement_cfg, arm, seed, path, oracle)

    return SimpleNamespace(
        name="drd2",
        title="Molecular design  ·  SMILES-DRD2",
        oracle=oracle,
        make_grammar=make_grammar,
        make_policy=make_policy,
    )
