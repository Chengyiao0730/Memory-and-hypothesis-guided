"""Linux defaults. Every run freezes its effective protocol in runs/<name>/protocol.json."""

import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS = json.loads((ROOT / "models.json").read_text())
TASK = "peptide"  # peptide | drd2
EXPERIMENT = "EBase"  # only the domain-model baseline
PRESET = "paper"
ACTION = "train"
DEVICE = "cuda:0"
OUTPUT_DIR = ROOT.parents[1] / "runs"
PRESETS = {
    "paper": dict(rounds=100, seeds=list(range(20)), critic_steps=10, ipo_epochs=5),
    "pilot": dict(rounds=12, seeds=[0], critic_steps=10, ipo_epochs=5),
    "smoke": dict(rounds=12, seeds=[0], critic_steps=2, ipo_epochs=1),
}
COMMON = dict(
    initial=10,
    pool=16,
    temperature=1.0,
    ucb_beta=4.0,
    ipo_beta=0.02,
    actor_lr=5e-4,
    pair_batch=32,
    margin_sd=0.5,
    rank=4,
    alpha=16,
    dropout=0.2,
    top_fraction=0.25,
    # Implementation choices not fully specified in the paper
    cap=4,
    critic_lr=5e-4,
    gp_lr=0.05,
    max_grad_norm=1.0,
    max_empty_pools=8,
    model_seed=137,
    targets=["attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj"],
)
SVM_SHA256 = "ef1f00e47d5e4670a45b0a4178db3c41b2e1aa9dad7113ac9d0f58e3f9d67532"


def parse_seeds(value):
    out = []
    for bit in value.split(","):
        m = re.fullmatch(r"(\d+)(?:-(\d+))?", bit.strip())
        if not m:
            raise ValueError("SEEDS must be e.g. 0-2 or 0,13,18")
        lo, hi = int(m[1]), int(m[2] or m[1])
        if not 0 <= lo <= hi < 100000:
            raise ValueError("Invalid seed range")
        out.extend(range(lo, hi + 1))
    if len(out) != len(set(out)):
        raise ValueError("Duplicate seeds")
    return out


def settings():
    task = os.getenv("TASK", TASK).lower()
    preset = os.getenv("PRESET", PRESET)
    if task not in MODELS or preset not in PRESETS:
        raise ValueError("TASK=peptide|drd2, PRESET=paper|pilot|smoke")
    if os.getenv("EXPERIMENT", EXPERIMENT).upper() not in {"EBASE", "E-BASE", "E0"}:
        raise ValueError("This project implements EBase only (E0 accepted as an alias)")
    tiny = preset == "smoke"
    name = os.getenv("RUN_NAME") or f"{task}_EBase_{preset}"
    if not re.fullmatch(r"[\w.-]+", name) or name in {".", ".."}:
        raise ValueError("Invalid RUN_NAME")
    spec = MODELS[task]
    folder = ROOT.parents[1] / "models" / spec["repo"].split("/")[1]
    cfg = dict(
        COMMON,
        **PRESETS[preset],
        task=task,
        preset=preset,
        tiny=tiny,
        method="EBase",
        model=spec["repo"],
        revision=spec["revision"],
        device=os.getenv("DEVICE", "cpu" if tiny else DEVICE),
        cpu_threads=int(os.getenv("CPU_THREADS", "4")),
        embed_batch=int(os.getenv("EMBED_BS", "32")),
        actor_batch=int(os.getenv("ACTOR_BS", "16")),
    )
    if os.getenv("SEEDS"):
        cfg["seeds"] = parse_seeds(os.environ["SEEDS"])
    if min(cfg[k] for k in ("embed_batch", "actor_batch", "cpu_threads")) < 1:
        raise ValueError("Batch sizes and CPU_THREADS must be positive")
    if tiny:
        cfg["model"] = "SMOKE_RANDOM_GPT2"
    out = Path(os.getenv("OUTPUT_DIR") or OUTPUT_DIR).expanduser().resolve() / name
    model_dir = folder if tiny else Path(os.getenv("MODEL_DIR") or folder).expanduser().resolve()
    return cfg, model_dir, out
