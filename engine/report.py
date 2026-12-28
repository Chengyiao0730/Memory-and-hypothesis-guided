"""Post-run scoring, paired estimates and reports for all supported tasks."""

import csv
import json
import os
from itertools import combinations
from pathlib import Path
from statistics import fmean, stdev

METRICS = ("BSF", "Mean", "Top10", "PoolMean")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def table(path, rows):
    rows = list(rows)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def metrics(initial, selected, pools):
    return dict(
        BSF=max([*initial, *selected]),
        Mean=fmean(selected),
        Top10=fmean(sorted(selected, reverse=True)[:10]) if len(selected) >= 10 else None,
        PoolMean=fmean(pools),
    )


def evaluate(path, oracle, cfg):
    initial = [o["y"] for o in read(path / "initial.json")]
    selected, pools, trajectory = [], [], []
    spec = oracle.offline() if hasattr(oracle, "offline") else None
    seconds = 0.0
    if spec:
        save(path / "offline_scale.json", spec)
    deser = getattr(oracle, "deserialize_x", lambda x: x)
    for step in range(1, cfg["rounds"] + 1):
        row = read(path / "rounds" / f"{step:04d}.json")
        points = [deser(p["x"]) for p in row["candidates"]]
        if len(points) != cfg["pool"]:
            raise ValueError("Inconsistent pool size")
        chosen = row["observation"]
        if points[row["selected_index"]] != deser(chosen["x"]):
            raise ValueError("Selected candidate mismatch")
        selected.append(chosen["y"])
        scores = [y for y, source in oracle.score(points)]
        if abs(scores[row["selected_index"]] - selected[-1]) > 1e-8:
            raise ValueError("Offline score and online observation differ")
        seconds += row["seconds"]
        pools.append(fmean(scores))
        actor_mean = fmean(y for p, y in zip(row["candidates"], scores) if p["origin"] != "test")
        trajectory.append(
            dict(
                step=step,
                actor_pool=actor_mean,
                score=selected[-1],
                source=chosen["source"],
                probe=int(row["probe"]),
                pairs=len(row["pairs"]),
                pool_this_round=pools[-1],
                **metrics(initial, selected, pools),
            )
        )
        if spec:
            now = trajectory[-1]
            regret = (spec["opt"] - now["BSF"]) / spec["span"]
            now.update(Regret=regret, Top5Rate=sum(y >= spec["q95"] for y in selected) / step)
            if spec["raw_min"] is not None:
                now["RawBest"] = spec["raw_min"] + spec["raw_span"] * now["BSF"]
    table(path / "trajectory.csv", trajectory)
    scores = metrics(initial, selected, pools)
    scores.update(
        BSF_AUC=fmean(t["BSF"] for t in trajectory),
        ActorPoolMean=fmean(t["actor_pool"] for t in trajectory),
    )
    if spec:
        scores.update(
            Regret=now["Regret"], RegretAUC=fmean(t["Regret"] for t in trajectory), Top5Rate=now["Top5Rate"]
        )
        for n in (25, 50, 100):
            if n <= len(trajectory):
                scores[f"RegretAt{n}"] = trajectory[n - 1]["Regret"]
        if "RawBest" in now:
            scores["RawBest"] = now["RawBest"]
    requests = [read(p) for p in sorted((path / "planner").glob("*.json"))]
    scores.update(
        OnlineCalls=len(selected),
        Probes=sum(r["probe"] for r in trajectory),
        Plans=len(requests),
        APIRequests=sum(len(r["events"]) for r in requests),
        PlannerSeconds=sum(r["seconds"] for r in requests),
        Seconds=seconds,
    )
    if (path / "hypotheses.json").is_file():
        arm_path = path.parent / "arm.json"
        arm = read(arm_path) if arm_path.is_file() else {}
        save(path / "diagnostics.json", diagnostics(path, arm, scores, requests))
    save(path / "metrics.json", scores)
    return scores


def average(rows, fields=METRICS):
    out = {}
    for name in fields:
        xs = [r[name] for r in rows if r[name] is not None]
        out[name] = fmean(xs) if xs else None
        out[name + "_sd"] = stdev(xs) if len(xs) > 1 else None
    return out


def paired(rows, fields, group_starts):
    import numpy as np

    methods = sorted(set(r["method"] for r in rows))
    for a, b in combinations(methods, 2):
        groups = [{r["seed"]: r for r in rows if r["method"] == m} for m in (a, b)]
        if groups[0].keys() != groups[1].keys():
            raise ValueError(f"Missing matched seeds between {a} and {b}")
        seeds = sorted(groups[0])
        keys = sorted(set(s % 5 for s in seeds)) if group_starts else seeds
        if group_starts and len(set(sum(s % 5 == k for s in seeds) for k in keys)) > 1:
            print("Note: paired estimates weight each represented start equally.")
        for f in fields:
            if f in ("OnlineCalls", "Probes", "Plans", "APIRequests", "PlannerSeconds", "Seconds"):
                continue
            if any(group[s][f] is None for group in groups for s in seeds):
                continue  # e.g. Top10 for short debug runs
            diffs = {s: groups[1][s][f] - groups[0][s][f] for s in seeds}
            d = np.array(
                [
                    fmean(v for s, v in diffs.items() if s % 5 == k) if group_starts else diffs[k]
                    for k in keys
                ]
            )
            lo = hi = None
            if len(d) > 1:
                means = np.random.default_rng(2026).choice(d, (10000, len(d))).mean(axis=1)
                lo, hi = np.quantile(means, [0.025, 0.975])
            sign = -1 if f.startswith("Regret") else 1
            yield dict(
                contrast=b + " - " + a,
                metric=f,
                direction="min" if sign < 0 else "max",
                delta=float(d.mean()),
                ci_low=lo,
                ci_high=hi,
                paired_seeds=len(seeds),
                unit="start" if group_starts else "seed",
                units=len(d),
                wins=int((sign * d > 0).sum()),
                ties=int((d == 0).sum()),
                losses=int((sign * d < 0).sum()),
            )


def check_planners(arms):
    # Direct E2/E3 contrasts require the same Planner. E4 is a planned service change.
    if "E2" in arms and "E3" in arms:
        if arms["E2"].get("service") != arms["E3"].get("service"):
            raise ValueError("E2 and E3 have different Planner settings. Compare matched runs.")


def diagnostics(path, arm, stats=None, requests=None):
    # Use the actual saved requests. A plan may repeat a previous hypothesis.
    if stats is None:
        stats = read(path / "metrics.json")
    if requests is None:
        requests = [read(p) for p in sorted((path / "planner").glob("*.json"))]
    verdicts = read(path / "hypotheses.json")
    supported = sum(h["status"] == "supported" for h in verdicts)
    refuted = sum(h["status"] == "refuted" for h in verdicts)
    uncertain = sum(h["status"] == "inconclusive" for h in verdicts)
    tested = supported + refuted + uncertain
    events = [e for request in requests for e in request["events"]]
    pin = sum(e.get("prompt_tokens", 0) for e in events)
    pout = sum(e.get("completion_tokens", 0) for e in events)
    svc = arm.get("service") or {}
    a, b = svc.get("input_per_million"), svc.get("output_per_million")
    cost = None if None in (a, b, pin, pout) else (a * pin + b * pout) / 1e6
    return dict(
        hypotheses=len(verdicts),
        supported=supported,
        refuted=refuted,
        inconclusive=uncertain,
        accuracy=supported / (supported + refuted) if supported + refuted else None,
        coverage=tested / len(verdicts) if verdicts else None,
        inconclusive_rate=uncertain / tested if tested else None,
        observations=stats["OnlineCalls"],
        probes=stats["Probes"],
        planning_steps=stats["Plans"],
        http_requests=len(events),
        invalid_rate=sum(e["status"] == "invalid" for e in events) / len(events) if events else None,
        input_tokens=pin,
        output_tokens=pout,
        estimated_cost=cost,
        planner_seconds=stats["PlannerSeconds"],
        search_seconds=stats["Seconds"],
    )


def _paired_seed_tables(root, rows, fields):
    # Leave every per-seed difference available alongside the grouped intervals in paired.csv.
    by_method = {}
    for row in rows:
        by_method.setdefault(row["method"], {})[row["seed"]] = row
    changes, summaries = [], []
    for a, b in combinations(sorted(by_method), 2):
        diffs = []
        for seed, left in sorted(by_method[a].items()):
            right = by_method[b][seed]
            delta = {k: right[k] - left[k] if None not in (right[k], left[k]) else None for k in fields}
            changes.append(dict(contrast=f"{b}-{a}", seed=seed, **delta))
            diffs.append(delta)
        summaries.append(dict(contrast=f"{b}-{a}", seeds=len(diffs), **average(diffs, fields)))
    if changes:
        table(root / "paired_differences.csv", summaries)
        table(root / "paired_seeds.csv", changes)


def report(root, draw_figures=True):
    root = Path(root)
    diagnostic_rows = []
    cfg = read(root / "protocol.json")
    hpo = cfg["task"] in ("svm", "xgboost")
    rows, initial, curves = [], {}, {}
    files = sorted(root.glob("*/arm.json"))
    arms = {p.parent.name: read(p) for p in files}
    check_planners(arms)
    if len(set(cfg["seeds"])) != len(cfg["seeds"]):
        raise ValueError("Duplicate seeds in protocol")
    for arm in files:
        folder = arm.parent
        name = folder.name
        if name == "E13":
            name += "_" + read(arm)["source_experiment"]
        for seed in cfg["seeds"]:
            p = folder / f"seed_{seed:03d}"
            if not (p / "metrics.json").exists():
                raise ValueError(f"Incomplete run: {p}")
            start = read(p / "initial.json")
            if initial.setdefault(seed, start) != start:
                raise ValueError(f"Cold starts differ at seed {seed}")
            stats = read(p / "metrics.json")
            rows.append(dict(method=name, seed=seed, start=seed % 5 if hpo else seed, **stats))
            if (p / "diagnostics.json").is_file():
                diagnostic_rows.append(dict(method=name, seed=seed, **read(p / "diagnostics.json")))
            if "BSF" in stats:
                if stats.get("OnlineCalls", cfg["rounds"]) != cfg["rounds"]:
                    raise ValueError(f"Unexpected online budget {p}")
                with (p / "trajectory.csv").open(encoding="utf-8-sig") as f:
                    curve = list(csv.DictReader(f))
                if [int(t["step"]) for t in curve] != list(range(1, cfg["rounds"] + 1)):
                    raise ValueError(f"Unexpected trajectory length {p}")
                curves.setdefault(name, []).append(curve)
    if not rows:
        raise ValueError("No results to report")
    if any(r.keys() != rows[0].keys() for r in rows):
        raise ValueError("Different metric schemas. Report online and E13 results separately.")
    fields = list(rows[0])[3:]
    methods = sorted({r["method"] for r in rows})
    table(root / "per_seed.csv", rows)
    if diagnostic_rows:
        table(root / "diagnostics.csv", diagnostic_rows)
    summaries = []
    print("method n", " ".join(fields[:4]), "(mean +/- sample SD)")
    for m in methods:
        sub = [r for r in rows if r["method"] == m]
        summary = dict(method=m, n=len(sub), **average(sub, fields))
        summaries.append(summary)
        shown = []
        for field in fields[:4]:
            value, sd = summary[field], summary[field + "_sd"]
            item = "N/A" if value is None else f"{value:.5f}"
            if sd is not None:
                item += f" +/- {sd:.5f}"
            shown.append(item)
        print(m, len(sub), "  ".join(shown))
    table(root / "comparison.csv", summaries)
    table(root / "summary.csv", summaries)
    if hpo:
        table(
            root / "per_start.csv",
            [
                dict(
                    method=m,
                    start=t,
                    **average([r for r in rows if r["method"] == m and r["start"] == t], fields),
                )
                for m in methods
                for t in sorted({r["start"] for r in rows})
            ],
        )
        if set(range(5)) <= set(cfg["seeds"]):
            table(
                root / "first_five.csv",
                [
                    dict(
                        method=m, **average([r for r in rows if r["method"] == m and r["seed"] < 5], fields)
                    )
                    for m in methods
                ],
            )
    if len(methods) > 1:
        table(root / "paired.csv", paired(rows, fields, hpo))
        _paired_seed_tables(root, rows, fields)
    if curves:
        means = []
        for name, series in curves.items():
            for step, group in enumerate(zip(*series), 1):
                means.append(
                    dict(
                        method=name,
                        step=step,
                        **{
                            k: fmean(float(t[k]) for t in group) if group[0][k] else None
                            for k in group[0]
                            if k not in ("source", "step")
                        },
                    )
                )
        table(root / "curves.csv", means)
        from .dashboard import dashboard

        dashboard(root, cfg, methods, [f"{m} {arms[m].get('label', '')}".rstrip() for m in methods])
    if draw_figures:
        import config

        if config.ACTION == "plot" or config.PLOT_ENABLED:
            plot(root, cfg, rows, curves, fields)
    print("Results:", root, flush=True)
    return summaries


def plot(root, cfg, rows, curves, fields):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from .figures import TASK_META, export

    if curves:
        export(root, automatic=True)
        if "Regret" not in fields:
            return
    folder = root / "figures"
    folder.mkdir(exist_ok=True)
    title = TASK_META[cfg["task"]][0]
    colors = {"E0": "#49308d", "E1": "#287554", "E2": "#2176a4", "E3": "#cc491f", "E4": "#bb7220"}

    def finish(fig, filename):
        heading = cfg.get("title", title)
        fig.suptitle(
            f"{heading}    |    {len(cfg['seeds'])} seeds    |    mean and 25–75% range", fontsize=15
        )
        if cfg.get("note"):
            fig.supxlabel(cfg["note"], fontsize=10, color="#873815")
        for ext in ("png", "pdf"):
            fig.savefig(folder / (filename + "." + ext), dpi=230, bbox_inches="tight")
        plt.close(fig)

    if not curves:
        fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout="constrained")
        names = sorted(set(r["method"] for r in rows))
        for ax, f in zip(axes.flat, fields):
            for i, name in enumerate(names):
                v = [r[f] for r in rows if r["method"] == name]
                a, b = np.quantile(v, [0.25, 0.75])
                ax.vlines(i, a, b, lw=6, color="#94b7ce")
                ax.plot(i, fmean(v), "o", color="#512e86")
            ax.set_xticks(
                range(len(names)), [cfg.get("labels", {}).get(n, n.split("_")[-1]) for n in names]
            )
            ax.set_ylabel(f)
        finish(fig, "actor_only")
        return

    def lines(keys, filename):
        fig, axes = plt.subplots(
            len(keys) // 2, 2, figsize=(11, 4 * len(keys) // 2), layout="constrained", squeeze=False
        )
        for ax, (field, label) in zip(axes.flat, keys):
            for name, v in curves.items():
                values = np.asarray([[float(t[field]) if t[field] else np.nan for t in c] for c in v])
                ok = np.isfinite(values).all(axis=0)
                if not ok.any():
                    continue
                x = np.arange(1, len(ok) + 1)[ok]
                values = values[:, ok]
                color = colors.get(name)
                ax.plot(x, values.mean(axis=0), lw=2.2, label=name, color=color)
                ax.fill_between(x, *np.quantile(values, [0.25, 0.75], axis=0), color=color, alpha=0.12)
            ax.set(xlabel="Online evaluations after initialization", ylabel=label)
            ax.grid(alpha=0.2)
            if ax.lines:
                ax.legend(frameon=False)
        finish(fig, filename)

    lines([("Regret", "Normalized simple regret"), ("Top5Rate", "Fraction in top 5%")], "transfer")
