"""Rebuild the archived figures from the public CSV files without inference."""

from collections import defaultdict
from pathlib import Path

from engine.figures import aggregate_curves, render, trajectory
from engine.report import plot
from tools.export_results import ACTOR, N_STEPS, SEEDS, unpack, verify

ROOT = Path(__file__).resolve().parent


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

    for group, runs in groups.items():
        series = {
            m: [trajectory(traces[name, s], N_STEPS, initial[name, s], name) for s in SEEDS]
            for m, name in runs.items()
        }
        curves, source = aggregate_curves(series)
        plan = dict(seeds=list(SEEDS), rounds=N_STEPS, labels=runs.copy())
        if group in ("B1", "B2"):
            plan.update(task="catechol", title=f"Catechol  ·  Archive group {group}")
        else:
            plan["task"] = group
        if group == "B2":
            plan["labels"]["E4"] += "*"
            plan["note"] = "20 seeds, 25th–75th percentiles     /     * E4 protocol records Qwen 2"
        render(output / group, plan, sorted(series), curves, source, ("png", "pdf"))

    rows = []
    for row in unpack(files["actor_per_seed.csv"]):
        rows.append(dict(method=row["run"], seed=int(row["seed"]), **{k: float(row[k]) for k in ACTOR}))
    cfg = dict(
        task="catechol",
        title="Catechol  ·  Offline Actor",
        seeds=list(SEEDS),
        labels={"cat_E13_E2": "E2*"},
        note="* The E2 archive group matches B2_cat_E4 checkpoints for all 20 seeds.",
    )
    plot(output, cfg, rows, {}, ACTOR)
    print(f"Rebuilt online and offline figures in {output}")


if __name__ == "__main__":
    rebuild(ROOT / "results", ROOT / "reports" / "archive")
