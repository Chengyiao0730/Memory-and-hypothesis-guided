"""Export numeric records from the 16 A-Result groups or verify the CSV release.

Examples
    python tools/export_results.py /path/to/A-Result /new/output
    python tools/export_results.py --verify results

Only Python's standard library is required. Checkpoints are hashed as opaque bytes,
never deserialized. Inputs stay local. The exporter never copies prompts, raw
molecules, peptide sequences, credential-bearing configuration or machine paths.
"""

import argparse
from collections import defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import statistics as stats

ONLINE = ("BSF", "Mean", "Top10", "PoolMean", "BSF_AUC", "ActorPoolMean")
ACTOR = ("ActorMean", "ActorTop10", "ActorBest", "UniqueRate", "NovelRate", "BeatTrainingBestRate")
GROUPS = {
    **{f"B1_cat_E{i}": ("catechol", f"E{i}") for i in range(5)},
    **{f"B2_cat_E{i}": ("catechol", f"E{i}") for i in (0, 3, 4)},
    **{f"cat_E13_E{i}": ("catechol", f"E13_E{i}") for i in range(4)},
    **{f"drd2_E{i}": ("drd2", f"E{i}") for i in (0, 3)},
    **{f"pep_E{i}_all": ("peptide", f"E{i}") for i in (0, 3)},
}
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


def online_metrics(initial, rows, label):
    check(len(rows) == N_STEPS, f"{label}: unexpected trajectory length")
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


def export(source):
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
                    tables["trajectory"].append(
                        dict(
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
                    )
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
        comparisons="Per-seed metrics and group means and sample SDs checked against the archive.",
        files={k: dict(rows=len(tables[k[:-4]]), sha256=sha(b)) for k, b in sorted(files.items())},
    )
    files["manifest.json"] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    return files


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
    cards = tables["summary"] + tables["actor_summary"]
    check(len(cards) == len(GROUPS) and {r["run"] for r in cards} == set(GROUPS), "Unexpected runs")
    for name, (task, method) in GROUPS.items():
        is_actor = method.startswith("E13_")
        metrics = []
        for seed in SEEDS:
            key = name, seed
            label = f"{name} seed {seed}"
            obs = initial.pop(key)
            check([int(r["id"]) for r in obs] == list(range(N_INIT)), label)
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
                computed = online_metrics([numeric(r["y"]) for r in obs], traces.pop(key), label)
                (prior,) = scores.pop(key)
            compare(computed, prior, label)
            metrics.append(computed)
        report = next(r for r in cards if r["run"] == name)
        check((report["task"], report["method"], int(report["n"])) == (task, method, len(SEEDS)), name)
        compare(aggregate(metrics, ACTOR if is_actor else ONLINE), report, name)
    check(not any([initial, traces, samples, checkpoints, scores, actor_scores]), "Extra seed records")
    print("Verified 16 groups, 320 seed records, 24,000 online steps and 20,480 offline draws.")
    for row in manifest["runs"]:
        if row["run"].startswith("B2_") and row["protocol_model_family"] != "qwen3":
            print(f"Provenance note: {row['run']} records {row['protocol_model_family']} in its protocol.")
    conflicts = [r for r in tables["checkpoints"] if not bit(r["matches_expected"])]
    if conflicts:
        print(f"Provenance note: {len(conflicts)} E13 source labels need review. See checkpoints.csv.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="A-Result folder, or published CSV folder with --verify")
    parser.add_argument("destination", type=Path, nargs="?", help="New export directory")
    parser.add_argument(
        "--verify", action="store_true", help="Check the published CSVs and recompute metrics"
    )
    args = parser.parse_args()
    if args.verify:
        if args.destination is not None:
            parser.error("Expected only the release directory after --verify")
        files = {p.name: p.read_bytes().replace(b"\r\n", b"\n") for p in args.source.glob("*.csv")}
        files["manifest.json"] = (args.source / "manifest.json").read_bytes()
        verify(files)
    else:
        if args.destination is None or args.destination.exists():
            parser.error("Supply a new destination directory")
        files = export(args.source)
        verify(files)
        args.destination.mkdir(parents=True, exist_ok=False)
        for name, body in files.items():
            (args.destination / name).write_bytes(body)


if __name__ == "__main__":
    main()
