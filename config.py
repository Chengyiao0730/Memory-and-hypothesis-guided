"""Experiment settings for python run.py. Environment variables override these defaults."""

from copy import deepcopy
from pathlib import Path
import os
import re

ROOT = Path(__file__).resolve().parent
TABLES = ("hplc", "suzuki", "xgboost", "svm")
TASK = "catechol"
EXPERIMENT = "E0"  # A method name or a comma-separated list
PRESET = "paper"  # smoke, pilot or paper
ACTION = "train"  # plan, check, train, compare or plot
RUN_NAME = ""
OUTPUT_DIR = "runs"
SEEDS = ""  # Empty uses the preset. Examples include 0-2 and 0,13,18.
DEVICE = "cuda:0"
CPU_THREADS = 8
EMBED_BS = None
ACTOR_BS = None
FORCE_ACTOR_CHECKPOINT = None
MODEL_DIR = "models/Qwen2.5-7B"
EBASE_MODEL_DIR = ""
WARMUP_ROUNDS = 15
FREE_CONTEXT = False
USE_CHAT_TEMPLATE = True
USE_OUTLINES_DECODER = True
KEEP_OPT = False
FIXED_TEMP = False
STRICT_COLD = False
LOOKUP_TOL = 0.001

# OpenAI-compatible endpoints. Keep credentials in the environment.
PLANNER_BASE_URL = ""
PLANNER_MODEL = ""
E4_BASE_URL = ""
E4_MODEL = ""
E5_BASE_URL = ""
E5_MODEL = ""
PLANNER_MODE = "remote"
LOCAL_PLANNER_DIR = "models/Qwen3-4B"

# DRD2 selection and training controls
IPO_GUARD = 1
UCB_TOP = 1
STRUCT_PRIORITY = 1

# Offline actor evaluation
SOURCE_RUN = ""
SOURCE_EXPERIMENT = "E3"
E13_DRAWS = 256

PLOT_ENABLED = True
PLOT_METHODS = None
PLOT_FORMATS = ("pdf", "svg", "png")
PLOT_DPI = 300
PLOT_FOUR_METRICS = True


def _env_bool(name, default):
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    if raw not in ("0", "1", "false", "true", "no", "yes", "off", "on"):
        raise ValueError(f"Invalid boolean for {name}")
    return raw in ("1", "true", "yes", "on")


def _env(name):
    return os.getenv(name, "").strip() or globals()[name]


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


TASK = _env("TASK").lower()
PRESET = _env("PRESET")
ACTION = _env("ACTION").lower()
EXPERIMENT = _env("EXPERIMENT")
if EXPERIMENT.lower() == "ebase":
    EXPERIMENT = "EBase"
RUN_NAME = _env("RUN_NAME")
OUTPUT_DIR = _env("OUTPUT_DIR")
SEEDS = parse_seeds(_env("SEEDS")) if _env("SEEDS") else []
DEVICE = "cpu" if PRESET == "smoke" else _env("DEVICE")
CPU_THREADS = int(_env("CPU_THREADS"))
MODEL_DIR = _env("MODEL_DIR")
EBASE_MODEL_DIR = _env("EBASE_MODEL_DIR")
EMBED_BS_OVERRIDE = int(_env("EMBED_BS")) if _env("EMBED_BS") is not None else None
ACTOR_BS_OVERRIDE = int(_env("ACTOR_BS")) if _env("ACTOR_BS") is not None else None
FORCE_ACTOR_CHECKPOINT = _env_bool("FORCE_ACTOR_CHECKPOINT", FORCE_ACTOR_CHECKPOINT)
USE_CHAT_TEMPLATE = _env_bool("USE_CHAT_TEMPLATE", USE_CHAT_TEMPLATE)
USE_OUTLINES_DECODER = _env_bool("USE_OUTLINES_DECODER", USE_OUTLINES_DECODER)
KEEP_OPT = _env_bool("KEEP_OPT", KEEP_OPT)
FIXED_TEMP = _env_bool("FIXED_TEMP", FIXED_TEMP)
STRICT_COLD = _env_bool("STRICT_COLD", STRICT_COLD)
FREE_CONTEXT = _env_bool("FREE_CONTEXT", FREE_CONTEXT)
WARMUP_ROUNDS = int(_env("WARMUP_ROUNDS"))
SOURCE_RUN = _env("SOURCE_RUN")
SOURCE_EXPERIMENT = _env("SOURCE_EXPERIMENT")
E13_DRAWS = int(_env("E13_DRAWS"))
PLANNER_MODE = _env("PLANNER_MODE")
LOCAL_PLANNER_DIR = _env("LOCAL_PLANNER_DIR")
PLOT_ENABLED = _env_bool("PLOT_ENABLED", PLOT_ENABLED)
PLOT_DPI = int(_env("PLOT_DPI"))


def _service(prefix, key, required=False):
    def field(suffix):
        flag = prefix + "_" + suffix
        group = {"PLANNER": "SMALL", "E4": "LARGE", "E5": "CLOSED"}[prefix]
        return (os.getenv(flag) or os.getenv(f"PLANNER_{group}_{suffix}") or globals()[flag]).strip()

    return dict(
        base_url=field("BASE_URL").rstrip("/"), model=field("MODEL"), key_env=key, require_key=required
    )


PLANNERS = {
    "small": _service("PLANNER", "VLLM_SMALL_KEY"),
    "large": _service("E4", "VLLM_LARGE_KEY"),
    "closed": _service("E5", "CLOSED_PLANNER_API_KEY", True),
}

DRD2_DOMAIN = dict(
    version="drd2_domain_v2",
    min_rings=1,
    min_heavy=6,
    max_heavy=45,
    exclude_chain_at=6,
    max_tokens=80,
    max_chars=100,
)
DRD2_ACTOR_RETRY = True
DRD2_RETRY_VERSION = "drd2_actor_retry_v1"
DRD2_RETRY_SCHEDULE = [
    [0, 1.0],
    [4, 0.5],
    [6, 0.25],
    [10, 0.125],
    [14, 0.0625],
    [20, 0.03125],
    [28, 0.015625],
    [40, 0.0078125],
]


def drd2_flags(method):
    """A single bit applies to both methods. An optional pair is always E0,E3 order."""

    def bit(name):
        raw = os.getenv(name, str(globals()[name])).strip()
        values = [s.strip() for s in raw.split(",")]
        if len(values) not in (1, 2) or any(s not in ("0", "1") for s in values):
            raise ValueError(f"{name} must be 0 or 1 (optional E0,E3 pair). Got {raw!r}.")
        if len(values) == 2 and method not in ("E0", "E3"):
            raise ValueError(f"Use a single value for {name} when running {method}")
        return values[-1 if method == "E3" else 0] == "1"

    return {name: bit(name) for name in ("IPO_GUARD", "UCB_TOP", "STRUCT_PRIORITY")}


PRESETS = {
    "smoke": dict(tiny=True, rounds=12, seeds=[0], critic_steps=2, ipo_epochs=1, actor_batch=8),
    "drd2_30": dict(tiny=False, rounds=30, seeds=[0, 13, 18], critic_steps=10, ipo_epochs=5, actor_batch=2),
    "pilot": dict(tiny=False, rounds=20, seeds=[0], critic_steps=10, ipo_epochs=5, actor_batch=2),
    "paper": dict(
        tiny=False, rounds=100, seeds=list(range(20)), critic_steps=10, ipo_epochs=5, actor_batch=2
    ),
}

COMMON = {
    "rf_seed": 42,  # Catechol 外部随机森林模拟器固定种子（独立于优化种子）
    "rf_trees": 500,
    "model_seed": 137,
    "initial": 10,  # 冷启动初始观测数（<= 中位数）
    "pool": 16,  # 每轮候选池大小，每轮送评 1 个点
    "temperature": 1.0,
    "max_draw_attempts": 64,  # 候选重复或非法时最多尝试批次数
    "retry_temp_step": 0.35,
    "lora": {
        "top_fraction": 0.25,
        "rank": 4,
        "alpha": 16,
        "dropout": 0.2,
        "targets": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    },
    "critic_lr": 0.0005,
    "gp_lr": 0.05,
    "embed_batch": 8,
    "ucb_beta": 4,
    "margin_sd": 0.5,
    "cap": 4,
    "ipo_beta": 0.02,
    "actor_lr": 0.0005,
    "pair_batch": 32,
    "max_grad_norm": 1.0,
}

# ==== 改进组记忆与假设验证配置（按任务自动匹配 delta 等参数） ====
TASK_DEFAULTS = {
    "catechol": {"delta": 0.05, "steps": [0.1, 1.0, 5.0]},
    "peptide": {"delta": 0.02},
    "drd2": {"delta": 0.03},
    "hplc": {"delta": 0.05},
    "suzuki": {"delta": 0.05},
    "svm": {"delta": 0.05},
    "xgboost": {"delta": 0.05},
}

IMPROVEMENT = {
    "delta": 0.05,
    "planner_every": 5,  # 每 5 轮规划一条主假设
    "ttl": 10,  # 假设有效轮次
    "probe_every": 5,  # 每 5 轮主动验证，0 表示关闭
    "elite_count": 3,
    "near_count": 3,
    "control_pairs": 3,
    "recent_outcomes": 3,
    "pending_count": 2,
    "basic_recent": 5,
    "min_guided_fraction": 0.25,
}

PLANNER_OPTIONS = dict(
    timeout=120,
    retries=2,
    max_tokens=4096,
    temperature=0.0,
    token_field="max_tokens",
    json_mode=False,
    input_per_million=None,
    output_per_million=None,
)

SENSITIVITY = {
    "PLAN_FREQ": [1, 5, 10],
    "PROBE_FREQ": [5, 10, 0],
    "MEM_SIZE": [1, 3, 5],
}


def resolve_path(value):
    return (ROOT / Path(value).expanduser()).resolve()


def settings(preset=None, task=None):
    """返回可写入 protocol.json 的独立快照，避免跨组状态污染。"""
    name = PRESET if preset is None else preset
    tname = TASK if task is None else task
    if name not in PRESETS:
        raise ValueError(f"Unknown PRESET in config.py: {name}")
    if tname not in TASK_DEFAULTS:
        raise ValueError(f"Unknown TASK in config.py: {tname}. Choose from {list(TASK_DEFAULTS)}")
    tiny = PRESETS[name]["tiny"]
    imp = {
        **IMPROVEMENT,
        **TASK_DEFAULTS[tname],
        "free_context": bool(FREE_CONTEXT),
        "warmup_rounds": 0 if tiny and not os.getenv("WARMUP_ROUNDS") else WARMUP_ROUNDS,
    }
    cfg = deepcopy({**COMMON, **PRESETS[name], "preset": name, "task": tname, "improvement": imp})
    if SEEDS:
        cfg["seeds"] = SEEDS.copy()
    if name == "pilot" and tname in ("peptide", "drd2"):
        cfg["rounds"] = 12
    cfg["device"] = "cpu" if tiny else DEVICE
    cfg["model"] = "random-Qwen2-4layers-32hidden" if tiny else str(resolve_path(MODEL_DIR))
    cfg["cpu_threads"] = CPU_THREADS
    if any(v is not None and v < 1 for v in (EMBED_BS_OVERRIDE, ACTOR_BS_OVERRIDE)):
        raise ValueError("Microbatch sizes must be positive")

    if tname in ("svm", "xgboost"):
        cfg["initial"] = 5
    if name == "paper" and tname in ("hplc", "suzuki"):
        cfg["rounds"] = 50
    cfg["aligned"] = dict(
        chat=USE_CHAT_TEMPLATE and not tiny,
        outlines=USE_OUTLINES_DECODER and not tiny and tname in ("catechol", "peptide"),
        keep_opt=KEEP_OPT,
        fixed_temp=FIXED_TEMP,
    )
    if tname == "catechol":
        cfg["aligned"].update(
            strict_cold=STRICT_COLD, lookup_tol=LOOKUP_TOL, bounds=[[0, 1], [2, 16], [175, 225]]
        )
    drd2_retry_on = DRD2_ACTOR_RETRY and tname == "drd2"
    if name == "drd2_30" and tname != "drd2":
        raise ValueError("drd2_30 requires TASK=drd2")
    if tname == "drd2":
        cfg["drd2_domain"] = deepcopy(DRD2_DOMAIN)
        cfg["aligned"].update(chat=False)
        cfg["drd2_fixed"] = dict(prompt="soft2", priority_rounds=15, limit=2.0, window=2)
    if drd2_retry_on:
        cfg["aligned"]["fixed_temp"] = True
        cfg["drd2_retry"] = dict(
            version=DRD2_RETRY_VERSION,
            schedule=deepcopy(DRD2_RETRY_SCHEDULE),
            temperature="base",
            validate_canonical=True,
        )
    cfg["micro_batch"] = dict(
        actor=ACTOR_BS_OVERRIDE, embed=EMBED_BS_OVERRIDE, checkpoint=FORCE_ACTOR_CHECKPOINT
    )
    cfg["protocol_version"] = "gnmi-1"
    if EXPERIMENT == "E13":
        if tname != "catechol" or not SOURCE_RUN or SOURCE_EXPERIMENT not in {"E0", "E1", "E2", "E3", "E4"}:
            raise ValueError("E13 needs TASK=catechol SOURCE_RUN=... SOURCE_EXPERIMENT=E0..E4")
        if E13_DRAWS < 10:
            raise ValueError("E13_DRAWS must be >= 10")
        cfg["eval_draws"] = E13_DRAWS
    return cfg
