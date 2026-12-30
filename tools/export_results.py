"""Export numeric data from A-Result and the four transfer tasks using the standard library.

python tools/export_results.py /path/to/A-Result /new/output --transfer /path/to/runs/runs --baselines transfer_baselines.json
"""

import argparse
import csv
import hashlib
import io
import json
import math
import statistics as stats
from collections import defaultdict
from pathlib import Path

ONLINE = ("BSF", "Mean", "Top10", "PoolMean", "BSF_AUC", "ActorPoolMean")
ACTOR = ("ActorMean", "ActorTop10", "ActorBest", "UniqueRate", "NovelRate", "BeatTrainingBestRate")
GROUPS = {
    **{f"B1_cat_E{i}": ("catechol", f"E{i}") for i in range(5)},
    **{f"B2_cat_E{i}": ("catechol", f"E{i}") for i in (0, 3, 4)},
    **{f"cat_E13_E{i}": ("catechol", f"E13_E{i}") for i in range(4)},
    **{f"drd2_E{i}": ("drd2", f"E{i}") for i in (0, 3)},
    **{f"pep_E{i}_all": ("peptide", f"E{i}") for i in (0, 3)},
}
SHARDS = {
    "hplc": ("hplc_v2",),
    "suzuki": ("suzuki_v2",),
    "xgboost": ("xgboost_v3_g0", "xgboost_v3_g1"),
    "svm": ("svm_v4_g0", "svm_v4_g1"),
}
TRANSFER = {f"{task}_E3": (task, "E3") for task in SHARDS}
BASELINE_METHODS = ("Random", "RF-UCB", "GP-EI")
BASELINE_METRICS = ("BSF", "Mean", "Top10", "Regret", "RegretAUC", "Top5Rate")
BASELINE_FIELDS = (*BASELINE_METRICS, "RegretAt25", "RegretAt50")
BUDGETS = {"hplc": (50, 10), "suzuki": (50, 10), "xgboost": (100, 5), "svm": (100, 5)}
TRANSFER_FIELDS = (
    *ONLINE,
    "Regret",
    "RegretAUC",
    "Top5Rate",
    "RegretAt25",
    "RegretAt50",
    "RegretAt100",
    "RawBest",
    "OnlineCalls",
    "Probes",
)
SEEDS = range(20)
N_STEPS, N_INIT, N_DRAWS = 100, 10, 256
TOL = 1e-10


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha(body):
    return hashlib.sha256(body).hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def pack(rows):
    f = io.StringIO(newline="")
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return f.getvalue().encode("utf-8")


def unpack(body):
    return list(csv.DictReader(io.StringIO(body.decode("utf-8-sig"), newline="")))


def numeric(value):
    n = float(value)
    check(math.isfinite(n), "Non-finite observation")
    return n


def bit(value):
    i = int(value)
    check(i in (0, 1) and numeric(value) == i, "Expected a binary flag")
    return i


def compare(actual, recorded, label):
    for name, value in actual.items():
        if value is None:
            check(recorded[name] in ("", None), f"{label}: expected blank {name}")
        else:
            check(
                math.isclose(value, numeric(recorded[name]), rel_tol=TOL, abs_tol=TOL),
                f"{label}: {name} differs from the source record",
            )


def online_row(record, r):
    return dict(
        **record,
        step=int(r["step"]),
        score=numeric(r["score"]),
        probe=bit(r["probe"]),
        pairs=int(r["pairs"]),
        actor_pool=numeric(r["actor_pool"]),
        pool_this_round=numeric(r["pool_this_round"]),
        BSF=numeric(r["BSF"]),
        Mean=numeric(r["Mean"]),
        Top10=numeric(r["Top10"]) if r["Top10"] else None,
        PoolMean=numeric(r["PoolMean"]),
    )


def online_metrics(initial, rows, label, budget=N_STEPS):
    check(len(rows) == budget, f"{label}: unexpected trajectory length")
    selected, pools, actors, bests = [], [], [], []
    best = max(initial)
    for i, r in enumerate(rows, 1):
        check(int(r["step"]) == i, f"{label}: missing or repeated step {i}")
        selected.append(numeric(r["score"]))
        pools.append(numeric(r["pool_this_round"]))
        actors.append(numeric(r["actor_pool"]))
        best = max(best, selected[-1])
        bests.append(best)
        metrics = dict(
            BSF=best,
            Mean=stats.fmean(selected),
            Top10=stats.fmean(sorted(selected)[-10:]) if i >= 10 else None,
            PoolMean=stats.fmean(pools),
        )
        compare(metrics, r, f"{label} step {i}")
    return dict(**metrics, BSF_AUC=stats.fmean(bests), ActorPoolMean=stats.fmean(actors))


def actor_metrics(rows, training_best, label):
    check(len(rows) == N_DRAWS, f"{label}: unexpected draw count")
    values = []
    for i, r in enumerate(rows):
        check(int(r["index"]) == i, f"{label}: missing or repeated draw {i}")
        values.append(numeric(r["y"]))
        check(
            bit(r["better_than_training_best"]) == int(values[-1] > training_best),
            f"{label}: inconsistent improvement flag",
        )
    return dict(
        ActorMean=stats.fmean(values),
        ActorTop10=stats.fmean(sorted(values)[-10:]),
        ActorBest=max(values),
        UniqueRate=stats.fmean(bit(r["first"]) for r in rows),
        NovelRate=stats.fmean(bit(r["novel"]) for r in rows),
        BeatTrainingBestRate=stats.fmean(bit(r["better_than_training_best"]) for r in rows),
    )


def aggregate(rows, fields):
    out = {}
    for k in fields:
        xs = [numeric(r[k]) for r in rows]
        out[k] = stats.fmean(xs)
        out[k + "_sd"] = stats.stdev(xs)
    return out


def export(source, transfer=None, baselines=None):
    """Return a sanitized, deterministic in-memory export of the fixed archive."""
    tables = defaultdict(list)
    runs = []
    checkpoints = {}
    attempts = []
    initials = {}

    def read_file(p):
        b = p.read_bytes()
        tables["source_files"].append(dict(file=p.relative_to(source).as_posix(), sha256=sha(b)))
        return b

    def read_json(p):
        return json.loads(read_file(p))

    for name, (task, method) in GROUPS.items():
        root = source / name
        cfg = read_json(root / "protocol.json")
        is_actor = method.startswith("E13_")
        fields = ACTOR if is_actor else ONLINE
        prefix = "actor_" if is_actor else ""
        check(cfg["task"] == task and sorted(cfg["seeds"]) == list(SEEDS), f"{name}: task or seed set")
        check(
            not cfg["tiny"] and cfg["initial"] == N_INIT and cfg["rounds"] == N_STEPS and cfg["pool"] == 16,
            f"{name}: unexpected protocol",
        )
        if is_actor:
            check(cfg["eval_draws"] == N_DRAWS, f"{name}: unexpected draw budget")
        family = next((k for k in ("qwen3", "qwen2") if k in cfg["model"].lower()), "unknown")
        included = sorted(p.name for p in (root / method).glob("seed_*"))
        check(included == [f"seed_{s:03d}" for s in SEEDS], f"{name}: seed folders differ")
        reported = unpack(read_file(root / "comparison.csv"))
        check(len(reported) == 1, f"{name}: expected one aggregate row")
        info = dict(run=name, task=task, method=method)
        seed_values = []
        trace_count = 0
        for seed in SEEDS:
            folder = root / method / f"seed_{seed:03d}"
            record = dict(run=name, seed=seed)
            label = f"{name} seed {seed}"
            obs = read_json(folder / "initial.json")
            check(
                len(obs) == N_INIT and [e["id"] for e in obs] == list(range(N_INIT)),
                f"{label}: expected {N_INIT} ordered initial observations",
            )
            scores = [numeric(e["y"]) for e in obs]
            check(initials.setdefault((task, seed), scores) == scores, f"{label}: initial scores differ")
            for i, y in enumerate(scores):
                tables["initial"].append(dict(**record, id=i, y=y))
            if is_actor:
                meta = read_json(folder / "source.json")
                rows = unpack(read_file(folder / "samples.csv"))
                best = numeric(meta["training_best"])
                computed = actor_metrics(rows, best, label)
                for r in rows:
                    tables["actor_samples"].append(
                        dict(
                            **record,
                            index=int(r["index"]),
                            y=numeric(r["y"]),
                            novel=bit(r["novel"]),
                            first=bit(r["first"]),
                            better_than_training_best=bit(r["better_than_training_best"]),
                        )
                    )
                attempts.append(
                    dict(
                        **record,
                        training_best=best,
                        eval_seed=int(meta["eval_seed"]),
                        checkpoint_sha256=meta["sha256"],
                    )
                )
            else:
                rows = unpack(read_file(folder / "trajectory.csv"))
                computed = online_metrics(scores, rows, label)
                for r in rows:
                    tables["trajectory"].append(online_row(record, r))
                trace_count += len(list((folder / "rounds").glob("*.json")))
                checkpoint = folder / "last.pt"
                if task == "catechol" and checkpoint.is_file():
                    digest = file_hash(checkpoint)
                    checkpoints[seed, digest] = name
                    tables["source_files"].append(
                        dict(file=checkpoint.relative_to(source).as_posix(), sha256=digest)
                    )
            compare(computed, read_json(folder / "metrics.json"), label)
            seed_values.append(dict(**record, **computed))
        tables[prefix + "per_seed"].extend(seed_values)
        totals = aggregate(seed_values, fields)
        compare(totals, reported[0], name)
        tables[prefix + "summary"].append(dict(**info, n=len(seed_values), **totals))
        runs.append(
            dict(
                **info,
                protocol_model_family=family,
                seeds=len(SEEDS),
                initial_per_seed=N_INIT,
                online_steps_per_seed=0 if is_actor else N_STEPS,
                offline_draws_per_seed=N_DRAWS if is_actor else 0,
                archived_round_json_count=trace_count,
            )
        )

    for row in attempts:
        key = row["seed"], row["checkpoint_sha256"]
        matched = checkpoints.get(key, "")
        expected = "B1_cat_" + row["run"].split("_")[-1]
        tables["checkpoints"].append(
            dict(
                **row, expected_run=expected, matched_run=matched, matches_expected=int(matched == expected)
            )
        )

    files = {name + ".csv": pack(rows) for name, rows in tables.items()}
    manifest = dict(
        schema=1,
        archive="A-Result",
        label_source="directory names",
        runs=runs,
        files={k: dict(rows=len(tables[k[:-4]]), sha256=sha(b)) for k, b in sorted(files.items())},
    )
    files["manifest.json"] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    return add_transfer(files, transfer, baselines) if transfer else files


def transfer_metrics(rows, observations, scale, label):
    """Derive the finite-table metrics from the observations and scoring scale."""
    opt, span, q95 = (numeric(scale[k]) for k in ("opt", "span", "q95"))
    check(span > 0, f"{label}: invalid objective range")
    hits = 0
    regret = []
    extra = {}
    for i, (row, obs) in enumerate(zip(rows, observations, strict=True), 1):
        score = numeric(row["score"])
        check(
            int(obs["step"]) == i and numeric(obs["y"]) == score, f"{label}: incorrect observation at {i}"
        )
        best = numeric(row["BSF"])
        regret.append((opt - best) / span)
        hits += score >= q95
        extra = dict(Regret=regret[-1], Top5Rate=hits / i)
        if scale["raw_min"] is not None:
            extra["RawBest"] = scale["raw_min"] + best * scale["raw_span"]
        compare(extra, obs, f"{label} step {i}")
    return dict(
        Regret=extra["Regret"],
        RegretAUC=stats.fmean(regret),
        Top5Rate=extra["Top5Rate"],
        RegretAt25=regret[24],
        RegretAt50=regret[49],
        RegretAt100=regret[99] if len(rows) == 100 else None,
        RawBest=extra.get("RawBest"),
        OnlineCalls=len(rows),
        Probes=sum(bit(row["probe"]) for row in rows),
    )


def transfer_summary(rows):
    fields = [k for k in TRANSFER_FIELDS if rows[0][k] is not None]
    values = aggregate(rows, fields)
    return {key: values.get(key) for f in TRANSFER_FIELDS for key in (f, f + "_sd")}


def add_baselines(tables, manifest, source):
    """Combine the three baseline methods and E3 in the transfer tables."""
    body = source.read_bytes()
    data = json.loads(body)
    tables["source_files"].append(dict(file="transfer_baselines.json", sha256=sha(body)))
    manifest["archive"].append("transfer_baselines.json")
    manifest["transfer_baselines"] = list(BASELINE_METHODS)
    scales = {r["task"]: r["scale"] for r in manifest["runs"] if r["run"] in TRANSFER}
    e3 = defaultdict(list)
    for row in tables["trajectory"]:
        if row["run"] in TRANSFER:
            e3[row["run"], int(row["step"])].append(numeric(row["BSF"]))

    for run, (task, _) in TRANSFER.items():
        info = data[task]
        rounds, initial = BUDGETS[task]
        check((info["rounds"], info["init"]) == (rounds, initial), task)
        scale = scales[task]
        compare({k: scale[k] for k in ("opt", "span", "q95")}, info, task)
        for step in range(1, rounds + 1):
            scores = e3[run, step]
            check(len(scores) == len(SEEDS), run)
            regrets = [(scale["opt"] - score) / scale["span"] for score in scores]
            tables["transfer_curves"].append(
                dict(
                    run=run,
                    task=task,
                    method="E3",
                    step=step,
                    BSF=stats.fmean(scores),
                    Regret=stats.fmean(regrets),
                    Regret_se=stats.stdev(regrets) / math.sqrt(len(regrets)),
                )
            )

        for method in BASELINE_METHODS:
            record = info["baselines"][method]
            name = f"{task}_{method}"
            label = dict(run=name, task=task, method=method)
            seeds = sorted(record["per_seed"], key=lambda r: r["seed"])
            check([r["seed"] for r in seeds] == list(SEEDS), name)
            for row in seeds:
                values = {k: numeric(row[k]) for k in BASELINE_FIELDS}
                tables["transfer_per_seed"].append(dict(run=name, seed=row["seed"], **values))
            fields = (*BASELINE_FIELDS, *(k + "_sd" for k in BASELINE_METRICS))
            summary = {k: numeric(record["summary"][k]) for k in fields}
            tables["transfer_summary"].append(dict(**label, n=len(seeds), **summary))
            curves = [record[key] for key in ("mean_bsf_curve", "mean_regret_curve", "se_regret_curve")]
            check(all(len(c) == rounds for c in curves), name)
            for step, (best, regret, se) in enumerate(zip(*curves, strict=True), 1):
                tables["transfer_curves"].append(
                    dict(
                        **label, step=step, BSF=numeric(best), Regret=numeric(regret), Regret_se=numeric(se)
                    )
                )


def add_transfer(files, source, baselines=None):
    """Append one E3 group per task. Shards may have different seed counts."""
    manifest = json.loads(files["manifest.json"])
    tables = defaultdict(list)
    for name in ("initial", "trajectory", "per_seed", "summary", "source_files"):
        tables[name] = unpack(files[name + ".csv"])

    def read(path):
        body = path.read_bytes()
        relative = path.relative_to(source).as_posix()
        tables["source_files"].append(dict(file="runs/runs/" + relative, sha256=sha(body)))
        return body

    for name, (task, _) in TRANSFER.items():
        budget, n_init = BUDGETS[task]
        records = {}
        scale = None
        base_cfg = None
        shards = {}
        for subdir in SHARDS[task]:
            root = source / subdir
            cfg = json.loads(read(root / "protocol.json"))
            seeds = sorted(cfg.pop("seeds"))
            cfg.pop("device", None)
            check(
                seeds and set(seeds) <= set(SEEDS) and len(seeds) == len(set(seeds)),
                f"{subdir}: invalid seeds",
            )
            check(
                cfg["task"] == task
                and cfg["preset"] == "paper"
                and not cfg["tiny"]
                and (cfg["rounds"], cfg["initial"], cfg["pool"]) == (budget, n_init, 16),
                f"{subdir}: unexpected protocol",
            )
            if base_cfg is None:
                base_cfg = cfg
            check(base_cfg == cfg, f"{subdir}: different shard settings")
            check(
                sorted(p.name for p in (root / "E3").glob("seed_*")) == [f"seed_{s:03d}" for s in seeds],
                f"{subdir}: seed folders differ",
            )
            shards[subdir] = seeds
            part = []
            for seed in seeds:
                label = f"{name} seed {seed}"
                check(seed not in records, f"{label}: duplicate seed")
                folder = root / "E3" / f"seed_{seed:03d}"
                start = json.loads(read(folder / "initial.json"))
                obs = json.loads(read(folder / "observations.json"))
                current_scale = json.loads(read(folder / "offline_scale.json"))
                if scale is None:
                    scale = current_scale
                check(scale == current_scale, f"{label}: different scale")
                rows = unpack(read(folder / "trajectory.csv"))
                check(len(start) == n_init and len(obs) == n_init + budget and obs[:n_init] == start, label)
                rec = dict(run=name, seed=seed)
                for j, o in enumerate(obs):
                    step = max(0, j - n_init + 1)
                    check(o["id"] == j and o["step"] == step and type(o["x"]) is int, label)
                    item = dict(**rec, id=j, step=step, point_id=o["x"], y=numeric(o["y"]))
                    if not step:
                        tables["initial"].append(dict(**rec, id=j, y=item["y"]))
                    row = rows[step - 1] if step else {}
                    for k in ("Regret", "Top5Rate", "RawBest"):
                        item[k] = numeric(row[k]) if k in row else None
                    tables["transfer_observations"].append(item)
                initial = [numeric(o["y"]) for o in start]
                online = online_metrics(initial, rows, label, budget)
                online_values = dict(**rec, **online)
                tables["per_seed"].append(online_values)
                extra = transfer_metrics(rows, tables["transfer_observations"][-budget:], scale, label)
                metrics = json.loads(read(folder / "metrics.json"))
                values = dict(**online, **extra)
                compare({k: v for k, v in values.items() if v is not None}, metrics, label)
                part.append(values)
                records[seed] = dict(**rec, shard=subdir, **values)
                prior = {o["x"] for o in start}
                check(len(prior) == n_init, f"{label}: repeated starting point")
                expected = [f"{i:04d}.json" for i in range(1, budget + 1)]
                check(sorted(p.name for p in (folder / "rounds").glob("*.json")) == expected, label)
                for step, row in enumerate(rows, 1):
                    tables["trajectory"].append(online_row(rec, row))
                    detail = json.loads(read(folder / "rounds" / expected[step - 1]))
                    candidates = detail["candidates"]
                    ids = [c["x"] for c in candidates]
                    ix = detail["selected_index"]
                    selected = obs[n_init + step - 1]
                    check(
                        detail["step"] == step
                        and detail["observation"] == selected
                        and bit(detail["probe"]) == bit(row["probe"])
                        and len(detail["pairs"]) == int(row["pairs"]),
                        f"{label}: step {step}",
                    )
                    origins = [c["origin"] for c in candidates]
                    check(
                        len(ids) == len(set(ids)) == 16
                        and not prior.intersection(ids)
                        and 0 <= ix < 16
                        and ids[ix] == selected["x"]
                        and [i for i, c in enumerate(candidates) if c["selected"]] == [ix]
                        and origins.count("test") == bit(row["probe"])
                        and (origins[ix] == "test") == bool(bit(row["probe"])),
                        f"{label}: pool {step}",
                    )
                    prior.add(ids[ix])
                    tables["transfer_pools"].append(
                        dict(
                            **rec,
                            step=step,
                            selected_index=ix,
                            origins="".join({"free": "F", "guided": "G", "test": "T"}[x] for x in origins),
                            **{f"x{i}": x for i, x in enumerate(ids)},
                        )
                    )
            (report,) = unpack(read(root / "comparison.csv"))
            check(report["method"] == "E3" and int(report["n"]) == len(seeds), subdir)
            compare({k: v for k, v in transfer_summary(part).items() if v is not None}, report, subdir)
        check(sorted(records) == list(SEEDS), f"{name}: missing seeds")
        results = [records[s] for s in SEEDS]
        info = dict(run=name, task=task, method="E3")
        tables["summary"].append(dict(**info, n=len(results), **aggregate(results, ONLINE)))
        tables["transfer_per_seed"].extend(results)
        tables["transfer_summary"].append(dict(**info, n=len(results), **transfer_summary(results)))
        manifest["runs"].append(
            dict(
                **info,
                protocol_model_family=base_cfg["architecture"],
                seeds=len(results),
                initial_per_seed=n_init,
                online_steps_per_seed=budget,
                offline_draws_per_seed=0,
                archived_round_json_count=len(results) * budget,
                source_shards=shards,
                data_sha256=base_cfg["data_sha256"],
                scale=scale,
            )
        )

    manifest.update(
        schema=2,
        archive=["A-Result", "runs/runs"],
        label_source="Archive directory names and task_E3 for combined transfer shards",
    )
    manifest.pop("comparisons", None)
    if baselines is not None:
        add_baselines(tables, manifest, baselines)
    for name, rows in tables.items():
        filename = name + ".csv"
        files[filename] = pack(rows)
        manifest["files"][filename] = dict(rows=len(rows), sha256=sha(files[filename]))
    files["manifest.json"] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    return files


def verify_transfer(rows, obs, pools, initial, meta, label):
    n_init = len(initial)
    check(len(obs) == n_init + len(rows) and len(pools) == len(rows), label)
    check([int(o["id"]) for o in obs] == list(range(len(obs))), label)
    check([int(o["step"]) for o in obs[:n_init]] == [0] * n_init, label)
    check([numeric(o["y"]) for o in obs[:n_init]] == initial, label)
    prior = {int(o["point_id"]) for o in obs[:n_init]}
    check(len(prior) == n_init, label)
    for i, (o, p, r) in enumerate(zip(obs[n_init:], pools, rows, strict=True), 1):
        ids = [int(p[f"x{k}"]) for k in range(16)]
        ix = int(p["selected_index"])
        origins = p["origins"]
        check(
            len(set(ids)) == 16
            and not prior.intersection(ids)
            and int(p["step"]) == i
            and 0 <= ix < 16
            and ids[ix] == int(o["point_id"])
            and len(origins) == 16
            and set(origins) <= set("FGT")
            and origins.count("T") == bit(r["probe"])
            and (origins[ix] == "T") == bool(bit(r["probe"])),
            f"{label} step {i}",
        )
        prior.add(ids[ix])
    return transfer_metrics(rows, obs[n_init:], meta["scale"], label)


def verify_baselines(per_seed, summaries, curves):
    baselines = set()
    for task in SHARDS:
        for method in BASELINE_METHODS:
            name = f"{task}_{method}"
            baselines.add(name)
            rows = []
            for seed in SEEDS:
                (row,) = per_seed.pop((name, seed))
                rows.append(row)
            summary = summaries[name]
            check(
                (summary["task"], summary["method"], int(summary["n"])) == (task, method, len(SEEDS)), name
            )
            values = aggregate(rows, BASELINE_METRICS)
            for key in ("RegretAt25", "RegretAt50"):
                values[key] = stats.fmean(numeric(row[key]) for row in rows)
            compare(values, summary, name)

    by_run = defaultdict(list)
    for row in curves:
        name = row["run"]
        check(name == f"{row['task']}_{row['method']}" and numeric(row["Regret_se"]) >= 0, name)
        by_run[name].append(row)
    check(set(by_run) == set(TRANSFER) | baselines, "Missing transfer curves")
    for name, curve in by_run.items():
        summary = summaries[name]
        budget, _ = BUDGETS[summary["task"]]
        check([int(r["step"]) for r in curve] == list(range(1, budget + 1)), name)
        values = dict(
            BSF=numeric(curve[-1]["BSF"]),
            Regret=numeric(curve[-1]["Regret"]),
            RegretAUC=stats.fmean(numeric(r["Regret"]) for r in curve),
        )
        compare(values, summary, name)
    return baselines


def verify(files):
    """Recalculate all release metrics using only the published numeric data."""
    manifest = json.loads(files["manifest.json"])
    tables = {}
    for name, spec in manifest["files"].items():
        check(name in files and sha(files[name]) == spec["sha256"], f"Checksum mismatch: {name}")
        rows = unpack(files[name])
        check(len(rows) == spec["rows"], f"Unexpected row count: {name}")
        tables[name[:-4]] = rows

    def grouped(name):
        out = defaultdict(list)
        for r in tables[name]:
            out[r["run"], int(r["seed"])].append(r)
        return out

    initial = grouped("initial")
    traces = grouped("trajectory")
    samples = grouped("actor_samples")
    checkpoints = grouped("checkpoints")
    scores = grouped("per_seed")
    actor_scores = grouped("actor_per_seed")
    ref = {r["file"]: r["sha256"] for r in tables["source_files"]}
    groups = dict(GROUPS)
    runs = {row["run"]: row for row in manifest["runs"]}
    if manifest["schema"] == 2:
        groups.update(TRANSFER)
        observations = grouped("transfer_observations")
        candidate_pools = grouped("transfer_pools")
        per_transfer = grouped("transfer_per_seed")
        transfer_cards = {row["run"]: row for row in tables["transfer_summary"]}
        expected = set(TRANSFER)
        if "transfer_baselines" in manifest:
            check(tuple(manifest["transfer_baselines"]) == BASELINE_METHODS, "Unexpected baseline methods")
            expected.update(verify_baselines(per_transfer, transfer_cards, tables["transfer_curves"]))
        check(
            len(tables["transfer_summary"]) == len(expected) and set(transfer_cards) == expected,
            "Unexpected transfer runs",
        )
    check(set(runs) == set(groups), "Unexpected groups")
    cards = tables["summary"] + tables["actor_summary"]
    check(len(cards) == len(groups) and {r["run"] for r in cards} == set(groups), "Unexpected runs")
    for name, (task, method) in groups.items():
        budget, n_init = BUDGETS.get(task, (N_STEPS, N_INIT))
        meta = runs[name]
        check(
            meta["seeds"] == len(SEEDS)
            and meta["initial_per_seed"] == n_init
            and meta["online_steps_per_seed"] == (0 if method.startswith("E13_") else budget),
            name,
        )
        is_actor = method.startswith("E13_")
        metrics = []
        for seed in SEEDS:
            key = name, seed
            label = f"{name} seed {seed}"
            obs = initial.pop(key)
            check([int(r["id"]) for r in obs] == list(range(n_init)), label)
            if is_actor:
                (record,) = checkpoints.pop(key)
                best = numeric(record["training_best"])
                if record["matched_run"]:
                    train = record["matched_run"]
                    file = f"{train}/{GROUPS[train][1]}/seed_{seed:03d}/last.pt"
                    check(ref[file] == record["checkpoint_sha256"], f"Checkpoint mismatch: {label}")
                computed = actor_metrics(samples.pop(key), best, label)
                (prior,) = actor_scores.pop(key)
            else:
                start = [numeric(r["y"]) for r in obs]
                series = traces.pop(key)
                computed = online_metrics(start, series, label, budget)
                if name in TRANSFER:
                    extended = verify_transfer(
                        series, observations.pop(key), candidate_pools.pop(key), start, meta, label
                    )
                    computed.update(extended)
                    (trow,) = per_transfer.pop(key)
                    check(seed in meta["source_shards"][trow["shard"]], label)
                    compare(computed, trow, label)
                (prior,) = scores.pop(key)
            compare({k: computed[k] for k in (ACTOR if is_actor else ONLINE)}, prior, label)
            metrics.append(computed)
        if name in TRANSFER:
            summary = transfer_cards[name]
            check(
                (summary["task"], summary["method"], int(summary["n"])) == (task, method, len(SEEDS)), name
            )
            compare(transfer_summary(metrics), summary, name)
        report = next(r for r in cards if r["run"] == name)
        check((report["task"], report["method"], int(report["n"])) == (task, method, len(SEEDS)), name)
        compare(aggregate(metrics, ACTOR if is_actor else ONLINE), report, name)
    check(not any([initial, traces, samples, checkpoints, scores, actor_scores]), "Extra seed records")
    if manifest["schema"] == 2:
        check(not any([observations, candidate_pools, per_transfer]), "Extra transfer rows")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="A-Result folder, or published CSV folder with --verify")
    parser.add_argument("destination", type=Path, nargs="?", help="New export directory")
    parser.add_argument(
        "--verify", action="store_true", help="Check the published CSVs and recompute metrics"
    )
    parser.add_argument("--transfer", type=Path, help="Directory containing the four finite-task runs")
    parser.add_argument("--baselines", type=Path, help="Transfer baseline JSON for the four tasks")
    args = parser.parse_args()
    if args.baselines is not None and args.transfer is None:
        parser.error("--baselines requires --transfer")
    if args.verify:
        if args.destination is not None or args.transfer is not None:
            parser.error("Expected only the release directory after --verify")
        files = {p.name: p.read_bytes().replace(b"\r\n", b"\n") for p in args.source.glob("*.csv")}
        files["manifest.json"] = (args.source / "manifest.json").read_bytes()
        verify(files)
        print(f"Loaded {len(json.loads(files['manifest.json'])['runs'])} experiment groups.")
    else:
        if args.destination is None or args.destination.exists():
            parser.error("Supply a new destination directory")
        files = export(args.source, args.transfer, args.baselines)
        verify(files)
        args.destination.mkdir(parents=True, exist_ok=False)
        for name, body in files.items():
            (args.destination / name).write_bytes(body)


if __name__ == "__main__":
    main()
