"""GGOLLuM 三任务统一实验配置文件（Catechol / Peptide-AMP / SMILES-DRD2）。
所有任务与实验组共享唯一入口 run.py，仅通过本文件或环境变量切换。
"""
from copy import deepcopy
from pathlib import Path
import os

# 直接在此填写各 Planner 的 API Key（免鉴权的本地/远端 vLLM 留空 "" 即可）
os.environ.setdefault("VLLM_SMALL_KEY", "")
os.environ.setdefault("VLLM_LARGE_KEY", "")
os.environ.setdefault("CLOSED_PLANNER_API_KEY", "")

ROOT = Path(__file__).resolve().parent


def _env_bool(name, default):
    val = os.getenv(name)
    if val is None or val.strip() == "":
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


# ==== 最常修改的选项（均支持同名环境变量实时覆写） ====
TASK = "drd2"
PRESET = "paper"               # "smoke" (CPU随机小模型自检) | "pilot" (7B 12轮预检) | "paper" (7B 20种子×100轮)
EXPERIMENT = "E0"              # "E0".."E9" | "P0" | "P1" | "CORE" | "P2" | "BRANCH" | ["E0","E3"]
ACTION = "train"               # "train" (训练/续跑) | "compare" (汇总并出图) | "plot" (仅重新出图)
RUN_NAME = None
MODEL_DIR = str(ROOT.parents[1] / "models" / "Qwen2.5-7B")
OUTPUT_DIR = str(ROOT.parents[1] / "runs")
DEVICE = "cuda:0"              # Linux 进程可见卡号。smoke 强制使用 CPU
CPU_THREADS = 8

# ==== 论文对齐与解码/优化控制（三任务通用，适用于 E0..E9 全部实验） ====
USE_CHAT_TEMPLATE = True        # 使用 Qwen System/User 对话模板（smoke 自动跳过）
USE_OUTLINES_DECODER = True     # Catechol & Peptide 使用 outlines_core 正则 FSM 解码（DRD2 用 SMILES+RDKit）
KEEP_OPT = False                # True: 同一种子跨轮复用 AdamW 动量并写入断点；False: 每轮新建 AdamW
FIXED_TEMP = False              # True: 固定基础温度采样；False: 重复时温和升温补采（DRD2 开启退火重试时自动固定）

# ==== Catechol 专用离线查表与边界设置（仅 TASK="catechol" 使用） ====
STRICT_COLD = False             # True: 按 [2, 16] 重算冷启动中位数；False: 沿用 [2, 15.99]（1227条数据下两者一致）
LOOKUP_TOL = 0.001              # 离线 Oracle 精确查表容差（独立于 same() 候选去重容差 0.005）

# ==== E3 探索-利用解耦（方案 A）与冷启动预热（方案 B），三任务统一支持 ====
FREE_CONTEXT = False            # 方案 A：False=双分支解耦(free纯探索，仅guided读记忆+假设)；True=原版(free也带记忆)
WARMUP_ROUNDS = 15              # 方案 B：前 K 轮全自由探索(满32对IPO)，第 K+1 轮起启用记忆/Planner/Probe；0=关闭

# ==== DRD2 采样期 LoRA 残差衰减补采（仅 TASK="drd2" 生效，E0 与 E3 严格统一） ====
# DRD2 v2 only. Actor and planned tests share this input domain. Cold starts keep their reference set.
DRD2_DOMAIN = dict(version="drd2_domain_v2", min_rings=1, min_heavy=6, max_heavy=45,
                   exclude_chain_at=6, max_tokens=80, max_chars=100)
DRD2_ACTOR_RETRY = True
DRD2_RETRY_VERSION = "drd2_actor_retry_v1"
DRD2_RETRY_SCHEDULE = [
    [0, 1.0], [4, 0.5], [6, 0.25], [10, 0.125],
    [14, 0.0625], [20, 0.03125], [28, 0.015625], [40, 0.0078125],
]

# ==== 显存与速度微批覆写（不写入 protocol.json，跨 24GB/32GB/48GB 显卡可随时改，不影响续跑与算法） ====
# 设为 None 按显存自动匹配：>=42GB(48G卡)->(128,16,False)；>=30GB(5090)->(32,4,True)；24GB(3090)->(8,1,True)
EMBED_BS_OVERRIDE = None
ACTOR_BS_OVERRIDE = None
FORCE_ACTOR_CHECKPOINT = None

# ==== 论文图设置（不改变训练协议，无需新建 RUN_NAME） ====
PLOT_ENABLED = True
PLOT_METHODS = None            # 默认全部已完成组，也可填 ["E0","E3"]
PLOT_FORMATS = ("pdf", "svg", "png")
PLOT_DPI = 600
PLOT_FOUR_METRICS = True

PRESETS = {
    "smoke": dict(tiny=True, rounds=12, seeds=[0], critic_steps=2, ipo_epochs=1, actor_batch=8),
    "drd2_30": dict(tiny=False, rounds=30, seeds=[0, 13, 18], critic_steps=10, ipo_epochs=5, actor_batch=2),
    "pilot": dict(tiny=False, rounds=12, seeds=[0], critic_steps=10, ipo_epochs=5, actor_batch=2),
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
if os.getenv("WARMUP_ROUNDS") is not None and os.environ["WARMUP_ROUNDS"].strip() != "":
    WARMUP_ROUNDS = int(os.environ["WARMUP_ROUNDS"])
# These three switches are resolved per experiment at startup, not per seed.
def drd2_flags(method):
    """A single bit applies to both methods. An optional pair is always E0,E3 order."""
    def bit(name):
        raw = os.getenv(name, "1").strip()
        values = [s.strip() for s in raw.split(",")]
        if len(values) not in (1, 2) or any(s not in ("0", "1") for s in values):
            raise ValueError(f"{name} must be 0 or 1 (optional E0,E3 pair). Got {raw!r}.")
        if len(values) == 2 and method not in ("E0","E3"):
            raise ValueError(f"Use a single value for {name} when running {method}")
        return values[-1 if method=="E3" else 0]=="1"
    return {name:bit(name) for name in ("IPO_GUARD","UCB_TOP","STRUCT_PRIORITY")}

PLOT_ENABLED = _env_bool("PLOT_ENABLED", PLOT_ENABLED)
PLOT_DPI = int(os.getenv("PLOT_DPI", PLOT_DPI))

# ==== 所有任务与方法共用训练超参（对齐原论文 Appendix F.2） ====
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
        "targets": ["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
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

# No credentials are included in this distribution.
def _service(prefix, key, required=False):
    return dict(base_url=os.getenv(prefix + "_BASE_URL", "").strip().rstrip("/"),
                model=os.getenv(prefix + "_MODEL", "").strip(), key_env=key, require_key=required)

PLANNERS = {
    "small": _service("PLANNER", "VLLM_SMALL_KEY"),
    "large": _service("E4", "VLLM_LARGE_KEY"),
}
PLANNERS["closed"] = _service("E5", "CLOSED_PLANNER_API_KEY", True)
PLANNERS["large"]["base_url"] = PLANNERS["large"]["base_url"] or PLANNERS["small"]["base_url"]

PLANNER_OPTIONS = dict(timeout=120, retries=2, max_tokens=4096, temperature=0.0,
                       token_field="max_tokens", json_mode=False,
                       input_per_million=None, output_per_million=None)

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
        "free_context": True if tiny and not os.getenv("FREE_CONTEXT") else bool(FREE_CONTEXT),
        "warmup_rounds": 0 if tiny and not os.getenv("WARMUP_ROUNDS") else int(WARMUP_ROUNDS),
    }
    cfg = deepcopy({**COMMON, **PRESETS[name], "preset": name, "task": tname, "improvement": imp})
    cfg["device"] = "cpu" if tiny else DEVICE
    cfg["model"] = "random-Qwen2-4layers-32hidden" if tiny else str(resolve_path(MODEL_DIR))
    cfg["cpu_threads"] = CPU_THREADS
    drd2_retry_on = bool(DRD2_ACTOR_RETRY and tname == "drd2")
    aligned = dict(
        chat=bool(USE_CHAT_TEMPLATE and not tiny),
        outlines=bool(USE_OUTLINES_DECODER and not tiny and tname in ("catechol", "peptide")),
        keep_opt=bool(KEEP_OPT),
        fixed_temp=True if drd2_retry_on else bool(FIXED_TEMP),
    )
    if tname == "catechol":
        aligned.update(
            strict_cold=bool(STRICT_COLD),
            lookup_tol=float(LOOKUP_TOL),
            bounds=[[0, 1], [2, 16], [175, 225]],
        )
    cfg["aligned"] = aligned
    if name == "drd2_30" and tname != "drd2":
        raise ValueError("drd2_30 requires TASK=drd2")
    if tname == "drd2":
        cfg["drd2_domain"] = deepcopy(DRD2_DOMAIN)
        cfg["aligned"].update(chat=False)
        cfg["drd2_fixed"] = dict(prompt="soft2", priority_rounds=15, limit=2.0, window=2)
        if tiny and os.getenv("WARMUP_ROUNDS"):
            cfg["improvement"]["warmup_rounds"]=WARMUP_ROUNDS
        if tiny and os.getenv("FREE_CONTEXT"):
            cfg["improvement"]["free_context"]=FREE_CONTEXT
    if drd2_retry_on:
        cfg["drd2_retry"] = dict(
            version=DRD2_RETRY_VERSION,
            schedule=deepcopy(DRD2_RETRY_SCHEDULE),
            temperature="base",
            validate_canonical=True,
        )
    return cfg
