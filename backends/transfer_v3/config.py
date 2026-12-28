"""One Linux process per GPU. Environment variables override these settings."""
from copy import deepcopy
from pathlib import Path
import os

os.environ.setdefault("VLLM_SMALL_KEY", "")
os.environ.setdefault("VLLM_LARGE_KEY", "")
os.environ.setdefault("CLOSED_PLANNER_API_KEY", "")

ROOT = Path(__file__).resolve().parent


def _env_bool(name, default):
    val = os.getenv(name)
    if val is None or val.strip() == "":
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


TASK, EXPERIMENT, PRESET, ACTION = "catechol", "E0", "paper", "train"
RUN_NAME, OUTPUT_DIR = None, str(ROOT.parents[1] / "runs")
MODEL_DIR = str(ROOT.parents[1] / "models" / "Qwen2.5-7B")
DEVICE, CPU_THREADS = "cuda:0", 8
USE_CHAT_TEMPLATE, USE_OUTLINES_DECODER = True, True
KEEP_OPT, FIXED_TEMP, STRICT_COLD, LOOKUP_TOL = False, False, False, .001
FREE_CONTEXT, WARMUP_ROUNDS = False, 15
EMBED_BS_OVERRIDE, ACTOR_BS_OVERRIDE, FORCE_ACTOR_CHECKPOINT = None, None, None

# Finite-task unified v3 controls (enabled by default for hplc/suzuki/svm/xgboost; Catechol stays untouched).
UCB_TOP = _env_bool("UCB_TOP", True)
IPO_GUARD = _env_bool("IPO_GUARD", True)
RESIDUAL_CRITIC = _env_bool("RESIDUAL_CRITIC", True)

# No credentials are included in this distribution.
def _service(prefix, key, required=False):
    return dict(base_url=os.getenv(prefix + "_BASE_URL", "").strip().rstrip("/"),
                model=os.getenv(prefix + "_MODEL", "").strip(), key_env=key, require_key=required)

PLANNERS = {
    "small": _service("PLANNER", "VLLM_SMALL_KEY"),
    "large": _service("E4", "VLLM_LARGE_KEY"),
}

SOURCE_RUN = os.getenv("SOURCE_RUN", "")
SOURCE_EXPERIMENT = os.getenv("SOURCE_EXPERIMENT", "E3")
E13_DRAWS = int(os.getenv("E13_DRAWS", "256"))
PRESETS = {
    "smoke": dict(tiny=True, rounds=12, seeds=[0], critic_steps=2, ipo_epochs=1, actor_batch=8),
    "pilot": dict(tiny=False, rounds=20, seeds=[0], critic_steps=10, ipo_epochs=5, actor_batch=2),
    "paper": dict(tiny=False, rounds=100, seeds=list(range(20)), critic_steps=10, ipo_epochs=5, actor_batch=2),
}

# ==== 环境变量覆写（命令行传参即生效，不传时使用上面默认值） ====
if os.getenv("TASK"):
    TASK = os.environ["TASK"].strip().lower()
if os.getenv("PRESET"):
    PRESET = os.environ["PRESET"].strip()
if os.getenv("ACTION"):
    ACTION = os.environ["ACTION"].strip()
if os.getenv("RUN_NAME"):
    RUN_NAME = os.environ["RUN_NAME"].strip()
if os.getenv("DEVICE"):
    DEVICE = os.environ["DEVICE"].strip()
if os.getenv("MODEL_DIR"):
    MODEL_DIR = os.environ["MODEL_DIR"].strip()
if os.getenv("OUTPUT_DIR"):
    OUTPUT_DIR = os.environ["OUTPUT_DIR"].strip()
if os.getenv("EXPERIMENT"):
    _exp = [x.strip() for x in os.environ["EXPERIMENT"].split(",") if x.strip()]
    EXPERIMENT = _exp[0] if len(_exp) == 1 else _exp
if os.getenv("SEEDS"):
    _seeds = []
    for _p in os.environ["SEEDS"].split(","):
        _p = _p.strip()
        if "-" in _p:
            _a, _b = map(int, _p.split("-", 1))
            _seeds.extend(range(_a, _b + 1))
        elif _p:
            _seeds.append(int(_p))
    PRESETS[PRESET]["seeds"] = _seeds
if os.getenv("EMBED_BS"):
    EMBED_BS_OVERRIDE = int(os.environ["EMBED_BS"])
if os.getenv("ACTOR_BS"):
    ACTOR_BS_OVERRIDE = int(os.environ["ACTOR_BS"])
if os.getenv("CPU_THREADS"):
    CPU_THREADS = int(os.environ["CPU_THREADS"])
USE_CHAT_TEMPLATE = _env_bool("USE_CHAT_TEMPLATE", USE_CHAT_TEMPLATE)
USE_OUTLINES_DECODER = _env_bool("USE_OUTLINES_DECODER", USE_OUTLINES_DECODER)
KEEP_OPT = _env_bool("KEEP_OPT", KEEP_OPT)
FIXED_TEMP = _env_bool("FIXED_TEMP", FIXED_TEMP)
STRICT_COLD = _env_bool("STRICT_COLD", STRICT_COLD)
FREE_CONTEXT = _env_bool("FREE_CONTEXT", FREE_CONTEXT)
_EXPLICIT_WARMUP = os.getenv("WARMUP_ROUNDS") is not None and os.environ["WARMUP_ROUNDS"].strip() != ""
if _EXPLICIT_WARMUP:
    WARMUP_ROUNDS = int(os.environ["WARMUP_ROUNDS"])

COMMON = {
    "rf_seed": 42,              # Catechol 外部随机森林模拟器固定种子（独立于优化种子）
    "rf_trees": 500,
    "model_seed": 137,
    "initial": 10,              # 冷启动初始观测数（<= 中位数）
    "pool": 16,                 # 每轮候选池大小，每轮送评 1 个点
    "temperature": 1.0,
    "max_draw_attempts": 64,    # 候选重复或非法时最多尝试批次数
    "retry_temp_step": 0.35,
    "lora": {
        "top_fraction": 0.25, "rank": 4, "alpha": 16, "dropout": 0.2,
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

# ==== 改进组记忆与假设验证配置（按任务自动匹配） ====
TASK_DEFAULTS = {
    "catechol": {"delta": 0.05, "steps": [0.1, 1.0, 5.0]},
    "hplc": {"delta": 0.05, "min_guided_fraction": 0.35},
    "suzuki": {"delta": 0.05, "min_guided_fraction": 0.35},
    "svm": {"delta": 0.05, "min_guided_fraction": 0.35},
    "xgboost": {"delta": 0.05, "min_guided_fraction": 0.35},
}

IMPROVEMENT = {
    "delta": 0.05,
    "planner_every": 5,         # 每 5 轮规划一条主假设
    "ttl": 10,                  # 假设有效轮次
    "probe_every": 5,           # 每 5 轮主动验证，0 表示关闭
    "elite_count": 3, "near_count": 3, "control_pairs": 3,
    "recent_outcomes": 3, "pending_count": 2,
    "basic_recent": 5, "min_guided_fraction": 0.25,
}

PLANNER_OPTIONS = dict(
    timeout=120, retries=2, max_tokens=4096, temperature=0.0,
    token_field="max_tokens", json_mode=False,
    input_per_million=None, output_per_million=None,
)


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
    finite = tname != "catechol"
    env_warmup = os.getenv("WARMUP_ROUNDS")
    if env_warmup is not None and env_warmup.strip() != "":
        warmup = int(env_warmup)
    elif tiny:
        warmup = 0
    elif finite:
        warmup = 5
    else:
        warmup = int(WARMUP_ROUNDS)

    imp = {
        **IMPROVEMENT,
        **TASK_DEFAULTS[tname],
        "free_context": bool(FREE_CONTEXT),
        "warmup_rounds": warmup,
    }
    cfg = deepcopy({**COMMON, **PRESETS[name], "preset": name, "task": tname, "improvement": imp})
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
        outlines=USE_OUTLINES_DECODER and not tiny and tname == "catechol",
        keep_opt=KEEP_OPT, fixed_temp=FIXED_TEMP,
    )
    if tname == "catechol":
        cfg["aligned"].update(strict_cold=STRICT_COLD, lookup_tol=LOOKUP_TOL,
                              bounds=[[0, 1], [2, 16], [175, 225]])
        cfg["protocol_version"] = "transfer-2"
    else:
        cfg["protocol_version"] = "transfer-3"
        cfg["residual_critic"] = bool(RESIDUAL_CRITIC)
        cfg["gp_refine_steps"] = 3 if tiny else 25
        cfg["ucb_top"] = bool(UCB_TOP)
        cfg["ipo_guard"] = bool(IPO_GUARD)
        cfg["ipo_guard_cfg"] = dict(limit=2.0, window=2)
    cfg["micro_batch"] = dict(actor=ACTOR_BS_OVERRIDE, embed=EMBED_BS_OVERRIDE, checkpoint=FORCE_ACTOR_CHECKPOINT)
    if EXPERIMENT == "E13":
        if tname != "catechol" or not SOURCE_RUN or SOURCE_EXPERIMENT not in {"E0", "E1", "E2", "E3", "E4"}:
            raise ValueError("E13 needs TASK=catechol SOURCE_RUN=... SOURCE_EXPERIMENT=E0..E4")
        if E13_DRAWS < 10:
            raise ValueError("E13_DRAWS must be >= 10")
        cfg["eval_draws"] = E13_DRAWS
    return cfg
