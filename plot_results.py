"""Rebuild the archived figures from the public CSV files without inference."""

import json
from collections import defaultdict
from pathlib import Path

from engine.figures import aggregate_curves, render, trajectory
from engine.report import plot
from tools.export_results import ACTOR, SEEDS, unpack, verify

ROOT = Path(__file__).resolve().parent


def transfer_figure(observations, output):
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    tasks = {"hplc_E3": "HPLC", "suzuki_E3": "Suzuki", "xgboost_E3": "XGBoost", "svm_E3": "SVM"}
    fig, axes = plt.subplots(2, 4, figsize=(13, 5.4), sharex="col", layout="constrained")
    for col, (run, label) in enumerate(tasks.items()):
        axes[0, col].set_title(label, fontweight="bold", color="#243348")
        for row, (field, color) in enumerate((("Regret", "#225496"), ("Top5Rate", "#b74b23"))):
            ax = axes[row, col]
            y = np.array([[float(v[field]) for v in observations[run, s] if int(v["step"])] for s in SEEDS])
            steps = np.arange(1, y.shape[1] + 1)
            ax.fill_between(steps, *np.quantile(y, (0.25, 0.75), axis=0), color=color, alpha=0.14)
            ax.plot(steps, y.mean(axis=0), color=color, lw=2)
            ax.spines[["right", "top"]].set_visible(False)
            ax.set_xlim(0, len(steps))
            ax.grid(axis="y", alpha=0.2)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            if row:
                ax.set_ylim(0, 1.02)
                ax.yaxis.set_major_formatter(PercentFormatter(1))
            else:
                ax.set_ylim(bottom=0)
    axes[0, 0].set_ylabel("Normalized regret")
    axes[1, 0].set_ylabel("Top-5% rate")
    fig.supxlabel("Online evaluations")
    fig.suptitle("E3   ·   Mean and 25th–75th percentiles across 20 seeds", fontsize=13)
    for ext in ("png", "pdf"):
        fig.savefig(output / f"transfer.{ext}", dpi=250)
    plt.close(fig)


def rebuild(directory, output):
    files = {p.name: p.read_bytes().replace(b"\r\n", b"\n") for p in directory.glob("*.csv")}
    files["manifest.json"] = (directory / "manifest.json").read_bytes()
    verify(files)
    output.mkdir(parents=True, exist_ok=True)

    def grouped(filename):
        groups = defaultdict(list)
        for row in unpack(files[filename]):
            groups[row["run"], int(row["seed"])].append(row)
        return groups

    initial = grouped("initial.csv")
    traces = grouped("trajectory.csv")
    groups = defaultdict(dict)
    for row in unpack(files["summary.csv"]):
        name = row["run"]
        group = name[:2] if row["task"] == "catechol" else row["task"]
        groups[group][row["method"]] = name

    lengths = {r["run"]: r["online_steps_per_seed"] for r in json.loads(files["manifest.json"])["runs"]}
    for group, runs in groups.items():
        (rounds,) = {lengths[name] for name in runs.values()}
        series = {
            m: [trajectory(traces[name, s], rounds, initial[name, s], name) for s in SEEDS]
            for m, name in runs.items()
        }
        curves, source = aggregate_curves(series)
        plan = dict(seeds=list(SEEDS), rounds=rounds, labels=runs.copy())
        if group in ("B1", "B2"):
            plan.update(task="catechol", title=f"Catechol  ·  Archive group {group}")
        else:
            plan["task"] = group
        render(output / group, plan, sorted(series), curves, source, ("png", "pdf"))

    rows = []
    for row in unpack(files["actor_per_seed.csv"]):
        rows.append(dict(method=row["run"], seed=int(row["seed"]), **{k: float(row[k]) for k in ACTOR}))
    cfg = dict(
        task="catechol",
        title="Catechol  ·  Offline Actor",
        seeds=list(SEEDS),
        labels={row["method"]: row["method"].removeprefix("cat_") for row in rows},
    )
    plot(output, cfg, rows, {}, ACTOR)
    if "transfer_observations.csv" in files:
        transfer_figure(grouped("transfer_observations.csv"), output / "figures")
    print(f"Rebuilt online and offline figures in {output}")


if __name__ == "__main__":
    rebuild(ROOT / "results", ROOT / "reports" / "archive")
