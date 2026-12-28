"""Audit real DRD2 training records and the share of scaled retries without scoring any point."""

import json
from collections import Counter
from tasks.drd2.diagnostics import round_counts, format_counts
import sys
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(seed, protocol):
    history = {v["x"] for v in read(seed / "initial.json")}
    assert len(history) == protocol["initial"], "unexpected cold start"
    summary = Counter()
    for i in range(1, protocol["rounds"] + 1):
        row = read(seed / "rounds" / f"{i:04d}.json")
        cs = row["candidates"]
        xs = [p["x"] for p in cs]
        assert row["step"] == i and len(set(xs)) == len(xs) == protocol["pool"]
        assert not history.intersection(xs), f"history duplicate, step={i}"
        selected = row["selected_index"]
        assert [j for j, c in enumerate(cs) if c["selected"]] == [selected]
        assert row["observation"]["x"] == xs[selected] and row["observation"]["step"] == i
        history.add(xs[selected])
        probe = int(row["probe"])
        assert len(row["pairs"]) <= protocol["pool"] // 2 * protocol["cap"]
        assert sum(c["origin"] == "test" for c in cs) == probe
        batches = [b for branch in row["batches"].values() for b in branch]
        n = sum(b["accepted"] for b in batches)
        assert n == len(xs) - probe == len(row["answer_ids"])
        assert sum(b["sampled"] for b in batches) == row["draws"]
        counts = round_counts(row)
        assert counts["full_accepted"] + counts["scaled"] == n
        if protocol.get("drd2_domain"):
            assert row.get("sampling") == counts, f"sampling mismatch at step {i}"
            assert (
                counts["valid"]
                + sum(counts[k] for k in ("unfinished", "parse_rejected", "heavy_atoms", "rings", "chain"))
                == counts["sampled"]
            )
        if not protocol.get("drd2_retry"):
            assert counts["scaled"] == 0
        summary.update(counts)
    assert (seed / "metrics.json").is_file(), "metrics missing"
    print(
        f"{seed}: OK rounds={summary['rounds']} probes={summary['probes']} "
        f"scaled_rounds={summary['scaled_rounds']} {format_counts(summary)} "
        f"raw_valid={summary['valid']}/{summary['sampled']}"
    )
    return summary


def main():
    if not sys.argv[1:]:
        raise SystemExit("python drd2_check.py runs/<run_name> [more shards ...]")
    totals, seen, failed = {}, set(), False
    reference = None
    for arg in sys.argv[1:]:
        root = Path(arg)
        p = read(root / "protocol.json")
        sig = {k: p.get(k) for k in ("drd2_domain", "drd2_retry", "data_sha256", "rounds", "pool", "tiny")}
        if reference is not None and reference != sig:
            raise SystemExit("Mixed DRD2 protocols. Audit each protocol separately.")
        reference = sig
        if p["task"] != "drd2" or not (p.get("drd2_domain") or p.get("drd2_retry")):
            raise SystemExit(f"Unexpected protocol in {root}")
        arms = list(root.glob("*/arm.json"))
        if not arms:
            raise SystemExit(f"No arm in {root}")
        for arm in arms:
            name = arm.parent.name
            for num in p["seeds"]:
                seed = arm.parent / f"seed_{num:03d}"
                try:
                    if (name, num) in seen:
                        raise ValueError("duplicate arm and seed")
                    seen.add((name, num))
                    counts = check(seed, p)
                    a = totals.setdefault(name, Counter())
                    a["seeds"] += 1
                    a.update(counts)
                except (OSError, AssertionError, KeyError, ValueError) as exc:
                    failed = True
                    print(f"INCOMPLETE / INVALID {seed}: {type(exc).__name__} {exc}")
    for arm, a in totals.items():
        print(f"{arm}: {a['seeds']} completed seeds, {format_counts(a)}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so that all checks are enabled.")
    main()
