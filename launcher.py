"""Route one process to one experiment implementation without reinitializing PyTorch."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import runpy
import sys

ROOT = Path(__file__).resolve().parent
TABLES = {"hplc", "suzuki", "xgboost", "svm"}
DOMAIN = {"peptide", "drd2"}
TASKS = TABLES | DOMAIN | {"catechol"}
BACKENDS = {"core": TABLES | {"catechol"}, "transfer_v3": TABLES,
            "simple": DOMAIN | {"catechol"}, "ebase": DOMAIN}
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


def defaults():
    return {k: v for k, v in runpy.run_path(str(ROOT / "config.py")).items() if k.isupper()}


def absolute(path):
    return (ROOT / Path(path).expanduser()).resolve()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def identify(cfg):
    if cfg.get("method") == "EBase":
        return "ebase"
    version = str(cfg.get("protocol_version", ""))
    if version == "transfer-3":
        return "transfer_v3"
    if version.startswith("transfer-2"):
        return "core"
    if cfg.get("task") in DOMAIN | {"catechol"} and version in {"2", "4"}:
        return "simple"
    raise ValueError("Unrecognized protocol. Use a raw GnmiCode run directory.")


def choose(task, exp, requested):
    if task not in TASKS:
        raise ValueError(f"Unknown TASK={task!r}. Choose one of {sorted(TASKS)}")
    names = exp.split(",")
    if not all(names) or len(set(names)) != len(names):
        raise ValueError("EXPERIMENT requires distinct non-empty method names")
    if set(names) & {"EBase", "E13"} and len(names) != 1:
        raise ValueError("Run EBase or E13 separately")
    backend = requested
    if requested == "auto":
        backend = "ebase" if exp == "EBase" else ("simple" if task in DOMAIN else "core")
    if task not in BACKENDS.get(backend, set()) or (backend == "ebase") != (exp == "EBase"):
        raise ValueError(f"Unsupported TASK={task} EXPERIMENT={exp} BACKEND={backend}")
    if task == "catechol" and backend == "core" and not set(names) <= {"E0","E1","E2","E3","E4","E13"}:
        raise ValueError("Catechol core supports E0–E4 and E13. Use BACKEND=simple for legacy selectors.")
    return backend


def prepare():
    cfg = defaults()
    env = os.environ
    for k, v in cfg.items():
        if k not in {"MODEL_DIR", "WARMUP_ROUNDS"} and v not in (None, ""):
            env.setdefault(k, str(v))
    # Historical Simple launchers used per-profile names for vLLM.
    for profile, key in (("SMALL", "PLANNER"), ("LARGE", "E4"), ("CLOSED", "E5")):
        for field in ("MODEL", "BASE_URL"):
            alias = env.get(f"PLANNER_{profile}_{field}")
            if alias:
                env.setdefault(f"{key}_{field}", alias)
    task = env["TASK"].strip().lower()
    exp = ",".join(s.strip() for s in env["EXPERIMENT"].split(","))
    if exp.lower() == "ebase":
        exp = "EBase"
    action = env["ACTION"].strip().lower()
    if action not in {"plan","train","check","compare","plot"}:
        raise ValueError("Use ACTION=plan, check, train, compare or plot")
    preset = env["PRESET"].strip()
    base = absolute(env["OUTPUT_DIR"])
    tag = env.get("RUN_NAME", "").strip() or f"{task}_{exp}_{preset}"
    tag = tag.replace(",", "_")
    if not NAME.fullmatch(tag) or tag in {".", ".."}:
        raise ValueError("Use letters, digits, underscores, dots and hyphens for RUN_NAME")
    if action in {"compare", "plot"}:
        prior = read(base / tag / "protocol.json")
        task, preset = prior["task"], prior["preset"]
        backend = identify(prior)
        exp = "EBase" if backend == "ebase" else "E0"
        env.pop("SEEDS", None)
    else:
        backend = choose(task, exp, env["BACKEND"].lower())
    env.update(TASK=task, EXPERIMENT=exp, ACTION=action, PRESET=preset,
               OUTPUT_DIR=str(base), RUN_NAME=tag, BACKEND=backend)
    if preset == "smoke":
        env["DEVICE"] = "cpu"
    if preset != "smoke" and backend != "transfer_v3":
        env.setdefault("WARMUP_ROUNDS", str(cfg["WARMUP_ROUNDS"]))
    if backend == "ebase":
        # An inherited Qwen path must never override a domain checkpoint.
        if env.get("EBASE_MODEL_DIR"):
            env["MODEL_DIR"] = str(absolute(env["EBASE_MODEL_DIR"]))
        elif env.get("MODEL_DIR"):
            model = absolute(env["MODEL_DIR"])
            meta = model / "config.json"
            if meta.is_file() and read(meta).get("model_type", "").startswith("qwen"):
                print("EBase ignores the inherited Qwen MODEL_DIR. Using models/ instead.")
                env.pop("MODEL_DIR")
            else:
                env["MODEL_DIR"] = str(model)
    else:
        env["MODEL_DIR"] = str(absolute(env.get("MODEL_DIR") or cfg["MODEL_DIR"]))
    for var in ("SOURCE_RUN", "LOCAL_PLANNER_DIR"):
        if env.get(var):
            env[var] = str(absolute(env[var]))
    if env.get("SEEDS"):
        items = env["SEEDS"].split(",")
        if not all(re.fullmatch(r"\d+(-\d+)?", item.strip()) for item in items):
            raise ValueError("SEEDS must look like 0-2 or 0,13,18")
        seen = set()
        for item in items:
            pair = item.split("-")
            if int(pair[-1]) > 99999:
                raise ValueError("Use seeds in 0..99999")
            batch = range(int(pair[0]), int(pair[-1])+1)
            if not seen.isdisjoint(batch):
                raise ValueError("SEEDS contains duplicate values")
            seen.update(batch)
            if int(pair[0]) > int(pair[-1]):
                raise ValueError("SEEDS contains a reversed range")
    if preset not in {"smoke","pilot","paper"} and not (preset == "drd2_30" and task=="drd2" and backend=="simple"):
        raise ValueError(f"Unknown PRESET={preset}")
    mode = active_mode(task,backend)
    if action in {"plan","check","train"} and backend=="core" and task in TABLES:
        valid = {"legacy","design","local"} if task=="hplc" else {"legacy","design"}
        if mode not in valid:
            raise ValueError(f"Unknown transfer setting {mode!r} for {task}")
    if env["PLANNER_MODE"] not in {"remote","local"}:
        raise ValueError("Use PLANNER_MODE=remote or local")
    if action not in {"compare","plot"} and env["PLANNER_MODE"] == "local":
        if not (task in TABLES and exp=="E3" and preset=="paper" and backend=="core"):
            raise ValueError("In-process Planner supports only core transfer E3 paper")
        env.update(PLANNER_BASE_URL="http://127.0.0.1:12349/v1", PLANNER_MODEL="Qwen3-4B-local-bf16")
        if action != "plan" and not (Path(env["LOCAL_PLANNER_DIR"]) / "config.json").is_file():
            raise FileNotFoundError("Set LOCAL_PLANNER_DIR to the Qwen3-4B checkpoint")
    return backend


@contextmanager
def modules(backend):
    """Keep historically different training loops and checkpoint layouts isolated."""
    if backend not in BACKENDS:
        raise ValueError(backend)
    path = ROOT / "backends" / backend
    original = sys.path[:]
    shadow = {k: v for k,v in sys.modules.items() if k in ("config","run","engine","tasks")
              or k.startswith(("engine.", "tasks."))}
    for k in shadow:
        sys.modules.pop(k)
    sys.path.insert(0, str(path))
    try:
        yield path
    finally:
        sys.path[:] = original
        for k in list(sys.modules):
            if k in ("config","run","engine","tasks") or k.startswith(("engine.", "tasks.")):
                sys.modules.pop(k)
        sys.modules.update(shadow)


def active_mode(task, backend):
    if task not in TABLES:
        return None
    if backend == "transfer_v3":
        return "transfer_v3"
    return os.environ[{"hplc":"HPLC_MODE","suzuki":"FEATURE_MODE","xgboost":"FEATURE_MODE","svm":"SVM_MODE"}[task]]


def plan(backend):
    import config
    if backend == "ebase":
        cfg, model, _ = config.settings()
        methods, planners = ["EBase"], []
    else:
        from engine.experiments import select, specification
        methods = select(config.EXPERIMENT)
        cfg = config.settings()
        model = cfg["model"]
        planners = [m for m in methods if specification(m, True)["planner"]]
    print(json.dumps(dict(backend=backend, task=cfg["task"], methods=methods, preset=cfg["preset"],
        seeds=cfg["seeds"], rounds=cfg["rounds"], initial=cfg["initial"], pool=cfg["pool"],
        model=str(model), planner_methods=planners,
        planner_mode=("mock" if cfg["tiny"] else os.getenv("PLANNER_MODE")) if planners else None,
        transfer_setting=active_mode(cfg["task"],backend),
        drd2_flags={m:config.drd2_flags(m) for m in methods} if cfg["task"]=="drd2" and backend=="simple" else None,
        warmup_setting=cfg.get("improvement",{}).get("warmup_rounds"),
        free_context=cfg.get("improvement",{}).get("free_context"),
        output=str(Path(os.environ["OUTPUT_DIR"]) / os.environ["RUN_NAME"])), indent=2))


def launch():
    if len(sys.argv) > 1:
        raise SystemExit("Use TASK=... EXPERIMENT=... python run.py or edit config.py.")
    backend = prepare()
    env = os.environ
    with modules(backend) as directory:
        if env["ACTION"] == "plan":
            return plan(backend)
        task = env["TASK"]
        mode = {"hplc":"HPLC_MODE","suzuki":"FEATURE_MODE","xgboost":"FEATURE_MODE","svm":"SVM_MODE"}.get(task)
        variant = f" {mode}={env[mode]}" if mode and backend=="core" else ""
        if env["ACTION"] in {"compare", "plot"}:
            variant = " (saved protocol)"
        print(f"GnmiCode | {backend} | {task} | {env['ACTION']}{variant} | {env['RUN_NAME']}", flush=True)
        name = "local_infer.py" if env["PLANNER_MODE"]=="local" and env["ACTION"]=="train" else "run.py"
        runpy.run_path(str(directory / name), run_name="__main__")
