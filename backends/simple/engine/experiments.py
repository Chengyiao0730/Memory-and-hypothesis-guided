"""Resolve a study selector once. No API calls or model imports here."""
from copy import deepcopy
import os
import config

GROUPS = {
    "P0": ["E0","E3","E1","E2"],
    "P1": ["E4","E5","E6","E7"],
    "CORE": ["P0","P1"],
    "P2": ["PLAN_FREQ","PROBE_FREQ","MEM_SIZE"],
    "BRANCH": ["E3","E8","E9"],
}
LABELS = ["原版","仅记忆","仅假设","完整 · 小模型","完整 · 大模型","完整 · 闭源",
          "随机局部验证","原始历史","固定双路","单路引导"]


def catalog():
    groups = deepcopy(GROUPS)
    arms = {}
    for i,label in enumerate(LABELS):
        planner = {2:"small",3:"small",4:"large",5:"closed",8:"small",9:"small"}.get(i)
        arms[f"E{i}"] = dict(label=label, memory=i in (1,3,4,5,6,8,9), raw=i==7,
                             planner=planner, random_probe=i==6, overrides={},
                             mode={8:"fixed",9:"single"}.get(i,"adaptive" if planner else "free"))
    axes = {"PLAN_FREQ":("PLAN",["planner_every"]), "PROBE_FREQ":("PROBE",["probe_every"]),
            "MEM_SIZE":("MEM",["elite_count","near_count","control_pairs","recent_outcomes"])}
    for axis,(prefix,keys) in axes.items():
        groups[axis] = ["E3"]
        for n in config.SENSITIVITY[axis]:
            if type(n)!=int or n < (0 if prefix=="PROBE" else 1):
                raise ValueError(f"Invalid sweep value {axis}: {n}")
            if all(config.IMPROVEMENT[k]==n for k in keys):
                continue
            name = f"{prefix}_{n}"
            arms[name] = dict(arms["E3"],label=f"E3 · {name}",overrides=dict.fromkeys(keys,n))
            groups[axis].append(name)
    return arms,groups


def select(value):
    arms,groups = catalog()
    result = []
    def visit(item):
        if isinstance(item,(tuple,list)):
            for child in item:
                visit(child)
        elif item in groups:
            visit(groups[item])
        elif item in arms:
            if item not in result:
                result.append(item)
        else:
            raise ValueError(f"Unknown EXPERIMENT {item!r}. Choose from {list(arms)+list(groups)}")
    visit(value)
    if not result:
        raise ValueError("Choose at least one experiment")
    return result


def specification(name,tiny,task=None):
    arm = deepcopy(catalog()[0][name])
    arm["id"] = name
    task = task or config.TASK
    if task=="drd2":
        arm["switches"] = config.drd2_flags(name)
        if name in ("E0","E3"):
            arm["label"] = name
    backend = arm["planner"]
    if backend and not tiny:
        options = {**config.PLANNER_OPTIONS,**config.PLANNERS[backend]}
        if backend=="small":
            for field in ("base_url","model"):
                if os.getenv("PLANNER_"+field.upper()):
                    options[field] = os.environ["PLANNER_"+field.upper()].strip()
            if os.getenv("PLANNER_API_KEY"):
                options["key_env"] = "PLANNER_API_KEY"
        if backend == "large" and not os.getenv("VLLM_LARGE_KEY") and os.getenv("PLANNER_API_KEY"):
            options["key_env"] = "PLANNER_API_KEY"
        allowed = {"base_url","model","key_env","require_key","timeout","retries","max_tokens",
                   "temperature","token_field","json_mode","input_per_million","output_per_million"}
        if set(options)-allowed:
            raise ValueError(f"Unexpected planner settings for {backend}. Use key_env for credentials.")
        from .planner import validate_service
        validate_service(options)
        arm["service"] = options
    elif backend:
        arm["service"] = {"model":"offline-mock","mock":True}
    return arm
