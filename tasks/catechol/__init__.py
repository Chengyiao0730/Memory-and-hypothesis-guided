"""Catechol reaction optimization task entry."""

from pathlib import Path
from types import SimpleNamespace
from .benchmark import LOOKUP_TOL, Oracle
from .grammar import OutlinesCatecholGrammar, TrieCatecholGrammar
from .policy import E0Policy, Policy

DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "catechol_full_data_yields.csv"


def build_task(tiny=False, cfg=None):
    cfg = cfg or {}
    aligned = cfg.get("aligned", {})
    oracle = Oracle(
        DATA_PATH,
        rf_seed=cfg.get("rf_seed", 42),
        rf_trees=cfg.get("rf_trees", 500),
        lookup_tol=aligned.get("lookup_tol", LOOKUP_TOL),
        strict_cold=aligned.get("strict_cold", False),
    )

    def make_grammar(lm):
        if not lm.cfg["tiny"] and lm.aligned.get("outlines", True):
            return OutlinesCatecholGrammar(lm.tokenizer, oracle.space)
        return TrieCatecholGrammar(oracle.space, lm.encode)

    def make_policy(method, improvement_cfg, arm, seed, path):
        if method == "E0":
            return E0Policy(improvement_cfg, oracle.space)
        return Policy(improvement_cfg, arm, seed, path=path, space=oracle.space)

    return SimpleNamespace(
        name="catechol",
        title="Reaction optimization  ·  Catechol",
        oracle=oracle,
        make_grammar=make_grammar,
        make_policy=make_policy,
    )
