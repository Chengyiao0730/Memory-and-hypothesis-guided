"""python merge_shards.py NEW_NAME runs/first_g* runs/second_g*"""

import os
from pathlib import Path
import re
import shutil
import sys
import tempfile

import config
from engine.report import read, save

NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
SEED_FILES = (
    "initial.json",
    "metrics.json",
    "trajectory.csv",
    "samples.csv",
    "source.json",
    "offline_scale.json",
    "diagnostics.json",
)


def merge(name, shards):
    if not NAME.fullmatch(name) or not shards:
        raise ValueError("Specify a new output name and at least one shard.")
    base = config.resolve_path(os.getenv("OUTPUT_DIR") or config.OUTPUT_DIR)
    target = base / name
    if target.exists():
        raise FileExistsError(f"Use a new output name. Already exists: {target}")
    paths = [(Path(s) if Path(s).is_dir() else base / s).resolve() for s in shards]
    if len(paths) != len(set(paths)):
        raise ValueError("Repeated shard directory")
    common = None
    arms, parts = {}, {}
    for src in paths:
        cfg = read(src / "protocol.json")
        seeds = cfg.pop("seeds")
        cfg.pop("device", None)
        if not seeds or any(type(s) is not int or s < 0 for s in seeds) or len(set(seeds)) != len(seeds):
            raise ValueError(f"Empty, invalid or repeated seed in {src}")
        if common is None:
            common = cfg
        if (common.get("method") == "EBase") != (cfg.get("method") == "EBase"):
            raise ValueError("Merge EBase separately and use compare.py for the cross-model comparison.")
        if common != cfg:
            delta = sorted(k for k in set(common) | set(cfg) if common.get(k) != cfg.get(k))
            raise ValueError(f"Different protocol in {src}: {delta}")
        files = sorted(src.glob("*/arm.json"))
        if not files:
            raise ValueError(f"No experiment metadata in {src}")
        for f in files:
            arm = read(f)
            label = f.parent.name
            if (label == "EBase") != (cfg.get("method") == "EBase"):
                raise ValueError(f"Method and protocol differ in {src}")
            expected_id = "E13" if label.startswith("E13_") else label
            if arm.get("id", expected_id) != expected_id:
                raise ValueError(f"Method and arm names differ in {f}")
            if label == "E13":
                label += "_" + arm["source_experiment"]
            if not NAME.fullmatch(label) or arms.setdefault(label, arm) != arm:
                raise ValueError(f"Different experiment settings for {label} in {src}")
            if label.startswith("E13_") and label != "E13_" + arm["source_experiment"]:
                raise ValueError(f"Wrong E13 source in {f}")
            for seed in seeds:
                folder = f.parent / f"seed_{seed:03d}"
                if (label, seed) in parts:
                    raise ValueError(f"Duplicate method and seed: {folder}")
                required = ["metrics.json", "initial.json"]
                required += (
                    ["samples.csv", "source.json"] if label.startswith("E13_") else ["trajectory.csv"]
                )
                for file in required:
                    if not (folder / file).is_file():
                        raise ValueError(f"Incomplete shard: {folder / file}")
                metrics = read(folder / "metrics.json")
                calls = metrics.get("online_evaluations" if label == "EBase" else "OnlineCalls")
                if calls is not None and calls != cfg["rounds"]:
                    raise ValueError(f"Wrong online budget: {folder}")
                parts[label, seed] = folder
    seeds = sorted({s for _, s in parts})
    if len(parts) != len(arms) * len(seeds):
        raise ValueError("Methods have different seed sets")
    if len({m.startswith("E13_") for m in arms}) > 1:
        raise ValueError("Merge E13 separately from online experiments.")
    ebase = common.get("method") == "EBase"
    if common["preset"] == "paper" and seeds != list(range(20)):
        if ebase:
            raise ValueError(f"Paper EBase aggregation requires seeds 0..19. Found {seeds}")
        print(f"WARNING: paper subset only. Seeds: {seeds}", flush=True)
    if ebase:
        from engine.ebase_metrics import report
    else:
        from engine.report import report
    base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=base, prefix=".merge-") as tmp:
        out = Path(tmp) / name
        save(out / "protocol.json", dict(common, seeds=seeds, device="merged"))
        save(out / "sources.json", [str(p) for p in paths])
        for label, arm in arms.items():
            save(out / label / "arm.json", arm)
        for (label, _), src in parts.items():
            dst = out / label / src.name
            if ebase:
                shutil.copytree(src, dst, ignore=shutil.ignore_patterns("*.tmp", "*.pt"))
                continue
            dst.mkdir()
            for item in SEED_FILES:
                if (src / item).is_file():
                    shutil.copy2(src / item, dst / item)
        report(out)
        if target.exists():
            raise FileExistsError(target)
        out.rename(target)
    print(f"Merged {common['task']} {sorted(arms)} seeds={seeds} -> {target}")
    return target


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    merge(sys.argv[1], sys.argv[2:])
