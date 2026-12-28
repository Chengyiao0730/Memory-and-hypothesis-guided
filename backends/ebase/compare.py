"""Read-only comparison: python compare.py NAME BASE_ALL QWEN_E0_ALL QWEN_E3_ALL"""

import math
import os
from pathlib import Path
import sys
import numpy as np
from config import OUTPUT_DIR
from engine.files import read, save, table
from engine.report import METRICS, series, summarize, plot


def compare(name, base, e0, e3):
    if Path(name).name != name or name in {"", ".", ".."}:
        raise ValueError("Choose an output name without path separators")
    dst = Path(os.getenv("OUTPUT_DIR") or OUTPUT_DIR) / name
    roots = dict(EBase=Path(base), E0=Path(e0), E3=Path(e3))
    configs = {m: read(p / "protocol.json") for m, p in roots.items()}
    cfg = configs["EBase"]
    seeds = sorted(cfg["seeds"])
    if len(seeds) != len(set(seeds)):
        raise ValueError("Duplicate seed")
    for m, c in configs.items():
        if sorted(c["seeds"]) != seeds or any(
            c[k] != cfg[k] for k in ("task", "tiny", "rounds", "pool", "initial")
        ):
            raise ValueError(f"Different task, seeds or budget: {m}")
    for key in ("drd2_fixed", "aligned", "model", "lora", "temperature", "ucb_beta", "ipo_beta"):
        if configs["E0"].get(key) != configs["E3"].get(key):
            raise ValueError(f"E0 vs E3 mismatch: {key}")
    arms = {m: read(p / m / "arm.json") for m, p in roots.items()}
    if arms["E0"].get("switches") != arms["E3"].get("switches"):
        raise ValueError("E0 vs E3 switches differ")
    summaries, raw, curves, starts = [], [], {}, {}
    for m, root in roots.items():
        rows, runs = [], []
        for s in seeds:
            path = root / m / f"seed_{s:03d}"
            cold = [(o["x"], o["y"]) for o in read(path / "initial.json")]
            ref = starts.setdefault(s, cold)
            if len(cold) != cfg["initial"] or any(
                a != x or not math.isclose(b, y, abs_tol=1e-8) for (a, b), (x, y) in zip(cold, ref)
            ):
                raise ValueError(f"Cold start different: {m} seed {s}")
            metrics = read(path / "metrics.json")
            runs.append(series(path, cfg["rounds"]))
            rows.append(dict(method=m, seed=s, **{k: metrics[k] for k in (*METRICS, "BSF_AUC")}))
        curves[m] = np.stack(runs)
        raw.extend(rows)
        summaries.append(summarize(m, rows))
    dst.mkdir(parents=True, exist_ok=False)
    save(dst / "sources.json", {m: str(p.resolve()) for m, p in roots.items()})
    table(dst / "summary.csv", summaries)
    table(dst / "per_seed.csv", raw)
    plot(dst, cfg, curves)
    print("Descriptive cross-implementation comparison:", dst)


if __name__ == "__main__":
    if len(sys.argv) != 5:
        raise SystemExit(__doc__)
    compare(*sys.argv[1:])
