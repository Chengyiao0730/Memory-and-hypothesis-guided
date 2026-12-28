"""python merge_shards.py NEW_NAME runs/first_g* runs/second_g*"""
from pathlib import Path
import os
import shutil
import sys
import tempfile

from launcher import NAME, absolute, defaults, identify, modules, read


def merge(name, sources):
    if not NAME.fullmatch(name) or not sources:
        raise ValueError("Specify a new output name and at least one shard.")
    base = absolute(os.getenv("OUTPUT_DIR") or defaults()["OUTPUT_DIR"])
    target = base / name
    if target.exists():
        raise FileExistsError(f"Use a new output name. Already exists: {target}")
    paths = [(Path(s) if Path(s).is_dir() else base / s).resolve() for s in sources]
    if len(paths) != len(set(paths)):
        raise ValueError("Repeated shard directory")
    configs = [read(p / "protocol.json") for p in paths]
    backend = identify(configs[0])
    task = configs[0]["task"]
    if any(identify(c) != backend or c["task"] != task for c in configs):
        raise ValueError("Use separate merges per task and backend. Use compare.py across EBase and Qwen.")
    os.environ.update(TASK=task, OUTPUT_DIR=str(base), PRESET=configs[0]["preset"])
    for key in ("SEEDS","EXPERIMENT","RUN_NAME"):
        os.environ.pop(key, None)
    if backend == "ebase":
        import runpy
        with modules(backend) as path:
            return runpy.run_path(str(path / "merge_shards.py"))["merge"](name, paths)

    common = None
    arms, parts = {}, {}
    for src, cfg in zip(paths, configs):
        seeds = cfg.pop("seeds")
        cfg.pop("device", None)
        if not seeds or len(set(seeds)) != len(seeds):
            raise ValueError(f"Empty or repeated seed in {src}")
        if common is None:
            common = cfg
        if common != cfg:
            delta = sorted(k for k in set(common) | set(cfg) if common.get(k) != cfg.get(k))
            raise ValueError(f"Different protocol in {src}: {delta}")
        files = sorted(src.glob("*/arm.json"))
        if not files:
            raise ValueError(f"No experiment metadata in {src}")
        for f in files:
            arm = read(f)
            label = f.parent.name
            if label == "E13":
                label += "_" + arm["source_experiment"]
            if not NAME.fullmatch(label) or arms.setdefault(label, arm) != arm:
                raise ValueError(f"Different experiment settings for {label} in {src}")
            for seed in seeds:
                folder = f.parent / f"seed_{seed:03d}"
                if (label, seed) in parts:
                    raise ValueError(f"Duplicate method and seed: {folder}")
                required = ["metrics.json","initial.json"]
                required += ["samples.csv","source.json"] if label.startswith("E13_") else ["trajectory.csv"]
                for file in required:
                    if not (folder / file).is_file():
                        raise ValueError(f"Incomplete shard: {folder / file}")
                metrics = read(folder / "metrics.json")
                if "OnlineCalls" in metrics and metrics["OnlineCalls"] != cfg["rounds"]:
                    raise ValueError(f"Wrong online budget: {folder}")
                parts[label, seed] = folder
    seeds = sorted({s for _,s in parts})
    if len(parts) != len(arms) * len(seeds):
        raise ValueError("Methods have different seed sets")
    if common["preset"] == "paper" and seeds != list(range(20)):
        print(f"WARNING: paper subset only. Seeds: {seeds}", flush=True)
    base.mkdir(parents=True, exist_ok=True)
    with modules(backend), tempfile.TemporaryDirectory(dir=base, prefix=".merge-") as tmp:
        from engine.report import report, save
        out = Path(tmp) / name
        save(out / "protocol.json", dict(common, seeds=seeds, device="merged"))
        save(out / "sources.json", [str(p) for p in paths])
        for label, arm in arms.items():
            save(out / label / "arm.json", arm)
        for (label, seed), src in parts.items():
            dst = out / label / src.name
            dst.mkdir()
            if backend == "simple":
                # The dashboard and diagnostics use the original per-round events.
                shutil.copy2(src / "hypotheses.json", dst / "hypotheses.json")
                for dirname in ("plans","rounds","planner"):
                    if (src / dirname).is_dir():
                        shutil.copytree(src / dirname, dst / dirname, ignore=shutil.ignore_patterns("*.pt","*.tmp"))
            for item in ("initial.json","metrics.json","trajectory.csv","samples.csv","source.json","offline_scale.json"):
                if (src / item).is_file():
                    shutil.copy2(src / item, dst / item)
        report(out)
        if target.exists():
            raise FileExistsError(target)
        out.rename(target)
    print(f"Merged {task} {sorted(arms)} seeds={seeds} -> {target}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    merge(sys.argv[1], sys.argv[2:])
