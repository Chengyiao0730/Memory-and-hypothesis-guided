"""Resolve a study selector once. No API calls or model imports here."""

from copy import deepcopy
import os
import config

ONLINE = ("E0", "E1", "E2", "E3")

GROUPS = {
    "P0": ["E0", "E3", "E1", "E2"],
    "P1": ["E4", "E5", "E6", "E7"],
    "CORE": ["P0", "P1"],
    "P2": ["PLAN_FREQ", "PROBE_FREQ", "MEM_SIZE"],
    "BRANCH": ["E3", "E8", "E9"],
}
LABELS = [
    "原版",
    "仅记忆",
    "仅假设",
    "完整 · 小模型",
    "完整 · 大模型",
    "完整 · 闭源",
    "随机局部验证",
    "原始历史",
    "固定双路",
    "单路引导",
]


def catalog():
    groups = deepcopy(GROUPS)
    arms = {}
    for i, label in enumerate(LABELS):
        planner = {2: "small", 3: "small", 4: "large", 5: "closed", 8: "small", 9: "small"}.get(i)
        arms[f"E{i}"] = dict(
            label=label,
            memory=i in (1, 3, 4, 5, 6, 8, 9),
            raw=i == 7,
            planner=planner,
            random_probe=i == 6,
            overrides={},
            mode={8: "fixed", 9: "single"}.get(i, "adaptive" if planner else "free"),
        )
    axes = {
        "PLAN_FREQ": ("PLAN", ["planner_every"]),
        "PROBE_FREQ": ("PROBE", ["probe_every"]),
        "MEM_SIZE": ("MEM", ["elite_count", "near_count", "control_pairs", "recent_outcomes"]),
    }
    for axis, (prefix, keys) in axes.items():
        groups[axis] = ["E3"]
        for n in config.SENSITIVITY[axis]:
            if type(n) != int or n < (0 if prefix == "PROBE" else 1):
                raise ValueError(f"Invalid sweep value {axis}: {n}")
            if all(config.IMPROVEMENT[k] == n for k in keys):
                continue
            name = f"{prefix}_{n}"
            arms[name] = dict(arms["E3"], label=f"E3 · {name}", overrides=dict.fromkeys(keys, n))
            groups[axis].append(name)
    return arms, groups


def select(value):
    arms, groups = catalog()
    result = []

    def visit(item):
        if isinstance(item, (tuple, list)):
            for child in item:
                visit(child)
        elif item in groups:
            visit(groups[item])
        elif item in arms:
            if item not in result:
                result.append(item)
        else:
            raise ValueError(f"Unknown EXPERIMENT {item!r}. Choose from {list(arms) + list(groups)}")

    names = [item.strip() for item in value.split(",")] if isinstance(value, str) else list(value)
    if not names or len(set(names)) != len(names):
        raise ValueError("Use one or more distinct method names")
    if "EBase" in names or "E13" in names:
        if names == ["EBase"] and config.TASK in ("peptide", "drd2"):
            return names
        if names == ["E13"] and config.TASK == "catechol":
            return names
        raise ValueError("Run EBase separately on peptide or drd2, or E13 separately on catechol")
    visit(names)
    if config.TASK in config.TABLES and not set(result) <= set(ONLINE):
        raise ValueError(f"{config.TASK} supports E0, E1, E2 and E3")
    if not result:
        raise ValueError("Choose at least one experiment")
    return result


def planner_service(name):
    """Resolve one endpoint and store only the name of its key variable."""
    from .planner import validate_service

    profile = catalog()[0][name]["planner"]
    prefix = {"small": "PLANNER", "large": "E4", "closed": "E5"}[profile]
    entry = config.PLANNERS[profile]
    # Never copy arbitrary config entries (e.g. a token) into arm.json.
    allowed = {"base_url", "model", "key_env", "require_key"} | set(config.PLANNER_OPTIONS)
    if set(entry) - allowed:
        raise ValueError(f"Unknown PLANNERS[{profile}] fields. Use key_env for authentication.")
    service = {**config.PLANNER_OPTIONS, **entry}
    url = os.getenv(prefix + "_BASE_URL") or entry["base_url"]
    if not url and profile == "large":
        url = os.getenv("PLANNER_BASE_URL") or config.PLANNERS["small"]["base_url"]
    model = os.getenv(prefix + "_MODEL") or entry["model"]
    service.update(base_url=url.strip().rstrip("/"), model=model.strip())
    if config.PLANNER_MODE == "local":
        service.update(
            base_url="http://127.0.0.1:12349/v1",
            model="Qwen3-4B-local-bf16",
            local_dir=str(config.resolve_path(config.LOCAL_PLANNER_DIR)),
            require_key=False,
        )
    elif profile != "closed" and not os.getenv(service["key_env"]) and os.getenv("PLANNER_API_KEY"):
        service["key_env"] = "PLANNER_API_KEY"
    if not service["base_url"] or not service["model"]:
        raise ValueError(f'{name} needs base_url and model in config.py PLANNERS["{profile}"].')
    validate_service(service)
    return service


def specification(name, tiny, task=None):
    task = task or config.TASK
    if name == "E13":
        return dict(
            id=name, planner=False, source_experiment=config.SOURCE_EXPERIMENT, draws=config.E13_DRAWS
        )
    arm = deepcopy(catalog()[0][name])
    arm["id"] = name
    if name == "E1" and task in config.TABLES:
        arm["mode"] = "fixed"
    if task == "drd2":
        arm["switches"] = config.drd2_flags(name)
    if arm["planner"]:
        arm["service"] = dict(mock=True, model="offline-mock") if tiny else planner_service(name)
    return arm
