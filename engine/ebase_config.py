"""Linux defaults. Every run freezes its effective protocol in runs/<name>/protocol.json."""

import json
import re

import config

ROOT = config.ROOT
MODELS = json.loads((ROOT / "models" / "ebase.json").read_text(encoding="utf-8"))
# EBase shares the optimization settings with Qwen and adapts the GPT-2 layer names.
PRESETS = {
    k: {key: spec[key] for key in ("rounds", "seeds", "critic_steps", "ipo_epochs")}
    for k, spec in config.PRESETS.items()
    if k in {"smoke", "pilot", "paper"}
}
PRESETS["pilot"]["rounds"] = 12
COMMON = {
    key: config.COMMON[key]
    for key in (
        "initial",
        "pool",
        "temperature",
        "ucb_beta",
        "ipo_beta",
        "actor_lr",
        "pair_batch",
        "margin_sd",
        "cap",
        "critic_lr",
        "gp_lr",
        "max_grad_norm",
        "model_seed",
    )
}
COMMON.update(
    config.COMMON["lora"],
    max_empty_pools=8,
    targets=["attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj"],
)
SVM_SHA256 = "ef1f00e47d5e4670a45b0a4178db3c41b2e1aa9dad7113ac9d0f58e3f9d67532"


def model_folder(task, *, use_override=True):
    if use_override and config.EBASE_MODEL_DIR:
        return config.resolve_path(config.EBASE_MODEL_DIR)
    return ROOT / "models" / MODELS[task]["repo"].split("/")[1]


def settings():
    task, preset = config.TASK, config.PRESET
    if task not in MODELS or preset not in PRESETS:
        raise ValueError("EBase requires TASK=peptide|drd2, PRESET=paper|pilot|smoke")
    tiny = preset == "smoke"
    name = (config.RUN_NAME or f"{task}_EBase_{preset}").replace(",", "_")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
        raise ValueError("Invalid RUN_NAME")
    spec = MODELS[task]
    cfg = dict(
        COMMON,
        **PRESETS[preset],
        task=task,
        preset=preset,
        tiny=tiny,
        method="EBase",
        model="SMOKE_RANDOM_GPT2" if tiny else spec["repo"],
        revision=spec["revision"],
        device=config.DEVICE,
        cpu_threads=int(config.CPU_THREADS),
        embed_batch=32 if config.EMBED_BS_OVERRIDE is None else int(config.EMBED_BS_OVERRIDE),
        actor_batch=16 if config.ACTOR_BS_OVERRIDE is None else int(config.ACTOR_BS_OVERRIDE),
    )
    if config.SEEDS:
        cfg["seeds"] = list(config.SEEDS)
    if min(cfg[k] for k in ("embed_batch", "actor_batch", "cpu_threads")) < 1:
        raise ValueError("Batch sizes and CPU_THREADS must be positive")
    out = config.resolve_path(config.OUTPUT_DIR) / name
    return cfg, model_folder(task, use_override=not tiny), out
