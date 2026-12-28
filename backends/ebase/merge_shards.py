"""Usage: python merge_shards.py peptide_EBase_all runs/peptide_EBase_v1_g*"""

import os
from pathlib import Path
import shutil
import sys
import tempfile

from config import OUTPUT_DIR
from engine.files import read, save
from engine.report import report


def merge(name, shards):
    root = Path(os.getenv("OUTPUT_DIR") or OUTPUT_DIR).resolve()
    if not name or Path(name).name != name or name in {".", ".."} or not shards:
        raise ValueError("Use a new RUN_NAME and at least one shard directory")
    target = root / name
    if target.exists():
        raise FileExistsError(f"Choose a new destination: {target}")
    roots = [(Path(p) if Path(p).is_dir() else root / p).resolve() for p in shards]
    proto, seeds = None, {}
    for p in roots:
        cfg = read(p / "protocol.json")
        shared = {k: v for k, v in cfg.items() if k not in ("seeds", "device")}
        if proto is None:
            proto = shared
        elif proto != shared:
            changed = [k for k in set(proto) | set(shared) if proto.get(k) != shared.get(k)]
            raise ValueError(f"Incompatible protocol {p}: {changed}")
        if cfg.get("method") != "EBase":
            raise ValueError("Use compare.py for distinct methods")
        for s in cfg["seeds"]:
            src = p / "EBase" / f"seed_{s:03d}"
            if s in seeds:
                raise ValueError(f"Duplicate seed {s}")
            if not (src / "metrics.json").is_file() or not (src / "trajectory.csv").is_file():
                raise ValueError(f"Incomplete seed {src}")
            seeds[s] = src
    if proto["preset"] == "paper" and sorted(seeds) != list(range(20)):
        raise ValueError(f"Paper aggregation requires seeds 0..19. Found {sorted(seeds)}")
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root, prefix=".merge-") as d:
        staging = Path(d) / name
        save(staging / "protocol.json", dict(proto, seeds=sorted(seeds), device="merged"))
        save(staging / "sources.json", [str(p) for p in roots])
        save(staging / "EBase" / "arm.json", read(roots[0] / "EBase" / "arm.json"))
        for src in seeds.values():
            shutil.copytree(
                src, staging / "EBase" / src.name, ignore=shutil.ignore_patterns("*.tmp", "last.pt")
            )
        report(staging)
        staging.rename(target)
    print("Merged:", target)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    merge(sys.argv[1], sys.argv[2:])
