"""Offline scoring. This module is called only after the last online round for a seed."""

import csv
import math
from statistics import fmean, stdev
import numpy as np

from .files import read, save, table

METRICS = ("BSF", "PoolMean", "Mean", "Top10")
LABELS = ("Best so far", "Pool mean", "Mean selected score", "Top-10 mean")
PANEL = ("BSF", "pool_this_round", "Mean", "Top10")


def evaluate(path, oracle, cfg):
    initial = read(path / "initial.json")
    seen = {o["x"] for o in initial}
    best = max(o["y"] for o in initial)
    picks, pool_means, trajectory = [], [], []
    for step in range(1, cfg["rounds"] + 1):
        row = read(path / "rounds" / f"{step:04d}.json")
        xs = [c["x"] for c in row["candidates"]]
        expected = next((i for i, x in enumerate(xs) if x and x not in seen), None)
        sel = row["observation"]
        if (
            row["step"] != step
            or len(xs) != cfg["pool"]
            or expected is None
            or expected != row["selected_index"]
            or xs[expected] != sel["x"]
        ):
            raise ValueError(f"Invalid selection at {path} step {step}")
        scores = oracle.score(xs)
        if not math.isclose(scores[expected], sel["y"], abs_tol=1e-10):
            raise ValueError("Oracle mismatch")
        seen.add(sel["x"])
        best = max(best, sel["y"])
        picks.append(sel["y"])
        valid = [v for v in scores if v is not None]
        pool_means.append(fmean(valid))
        trajectory.append(
            dict(
                step=step,
                BSF=best,
                Mean=fmean(picks),
                Top10=fmean(sorted(picks, reverse=True)[:10]) if step >= 10 else None,
                PoolMean=fmean(pool_means),
                pool_this_round=pool_means[-1],
                score=picks[-1],
                valid=len(valid),
                draws=row["draws"],
                pairs=len(row["pairs"]),
                selected_index=expected,
            )
        )
    table(path / "trajectory.csv", trajectory)
    summary = {k: trajectory[-1][k] for k in METRICS}
    summary.update(
        BSF_AUC=fmean(x["BSF"] for x in trajectory),
        online_evaluations=len(picks),
        valid_fraction=sum(x["valid"] for x in trajectory) / (cfg["pool"] * len(picks)),
        retries=sum(x["draws"] // cfg["pool"] - 1 for x in trajectory),
    )
    save(path / "metrics.json", summary)


def series(seed_path, rounds):
    with (seed_path / "trajectory.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if [int(r["step"]) for r in rows] != list(range(1, rounds + 1)):
        raise ValueError(f"Incomplete trajectory: {seed_path}")
    return np.array([[float(r[k]) if r[k] else np.nan for k in PANEL] for r in rows])


def summarize(method, entries):
    out = dict(method=method, seeds=len(entries))
    for key in (*METRICS, "BSF_AUC"):
        xs = [r[key] for r in entries if r[key] is not None]
        out[key] = fmean(xs) if xs else None
        out[key + "_sd"] = stdev(xs) if len(xs) > 1 else None
    return out


def plot(root, cfg, curves):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.8))
    title = {"drd2": "SMILES-DRD2", "peptide": "Peptide-AMP"}[cfg["task"]]
    n = len(next(iter(curves.values())))
    fig.suptitle(
        ("SMOKE ONLY   /   " if cfg["tiny"] else "") + title, fontsize=20, weight="bold", y=0.98
    )
    fig.text(
        0.5, 0.925, f"{n} seeds    /    Mean and 25th–75th percentiles", ha="center", color="#475569"
    )
    chart = []
    for name, matrix in curves.items():
        color = {"EBase": "#06796f", "E0": "#55349a", "E3": "#c74c22"}.get(name, "#394960")
        for i, ax in enumerate(axes.flat):
            valid = np.isfinite(matrix[:, :, i]).all(axis=0)
            if not valid.any():
                continue
            steps = np.arange(1, cfg["rounds"] + 1)[valid]
            a = matrix[:, valid, i]
            mean = a.mean(axis=0)
            q25, q75 = np.percentile(a, [25, 75], axis=0)
            ax.plot(steps, mean, label=name, lw=2.2, color=color)
            ax.fill_between(steps, q25, q75, alpha=0.13, color=color)
            chart.extend(
                dict(method=name, metric=PANEL[i], step=t, mean=m, q25=l, q75=h)
                for t, m, l, h in zip(steps, mean, q25, q75)
            )
    for ax, label in zip(axes.flat, LABELS):
        ax.set(xlabel="Iteration", ylabel=label, xlim=(0, cfg["rounds"]))
        ax.grid(color="#e2e8f0")
        ax.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=len(curves), frameon=False
    )
    fig.tight_layout(rect=(0, 0.055, 1, 0.90))
    folder = root / "figures"
    folder.mkdir(exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(folder / ("four_metrics." + ext), dpi=300)
    plt.close(fig)
    table(root / "curves.csv", chart)


def report(root):
    cfg = read(root / "protocol.json")
    data, curves = [], []
    for seed in cfg["seeds"]:
        p = root / "EBase" / f"seed_{seed:03d}"
        metrics = read(p / "metrics.json")
        if metrics["online_evaluations"] != cfg["rounds"]:
            raise ValueError(f"Wrong evaluation count at {p}")
        data.append(dict(method="EBase", seed=seed, **metrics))
        curves.append(series(p, cfg["rounds"]))
    summary = summarize("EBase", data)
    table(root / "per_seed.csv", data)
    table(root / "summary.csv", [summary])
    table(root / "comparison.csv", [summary])
    print(("SMOKE ONLY " if cfg["tiny"] else "") + str(summary), flush=True)
    plot(root, cfg, {"EBase": np.stack(curves)})
