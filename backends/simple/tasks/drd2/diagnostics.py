"""Audit only recorded data. Does not instantiate the oracle, query scores or modify training."""
from engine.report import read, save, table

# The displayed score is rounded to four decimal places in run.py.
def round_counts(row):
    batches = [b for v in row["batches"].values() for b in v]
    full = [b for b in batches if b["actor_scale"] == 1]
    reduced = [b for b in batches if b["actor_scale"] < 1]
    f0 = [v[0] for v in row["batches"].values() if v]
    return dict(rounds=1, probes=int(row["probe"]), actors=sum(b["accepted"] for b in batches),
                scaled=sum(b["accepted"] for b in reduced), scaled_rounds=int(bool(reduced)),
                sampled=sum(b["sampled"] for b in batches), valid=sum(len(b["raw"]) for b in batches),
                full_sampled=sum(b["sampled"] for b in full),
                full_valid=sum(len(b["raw"]) for b in full),
                full_accepted=sum(b["accepted"] for b in full),
                first_new=sum(b["accepted"] for b in f0), first_draws=sum(b["sampled"] for b in f0),
                unfinished=sum(b.get("unfinished", 0) for b in batches),
                parse_rejected=sum(b.get("parse_rejected", 0) for b in batches),
                **{k: sum(b.get("domain_rejected", {}).get(k, 0) for b in batches)
                   for k in ("rings", "heavy_atoms", "chain")},
                plateau=int(f'{row["observation"]["y"]:.4f}' == '0.0289'))


def rates(c):
    return dict(scaled_actor=c["scaled"]/max(c["actors"], 1),
                full_valid_rate=c["full_valid"]/max(c["full_sampled"], 1),
                full_accepted_rate=c["full_accepted"]/max(c["full_sampled"], 1),
                first_new_rate=c["first_new"]/max(c["first_draws"], 1),
                plateau_rate=c["plateau"]/max(c["rounds"], 1))


def format_counts(c):
    r = rates(c)
    return (f"scaled_actor={c['scaled']}/{c['actors']} ({r['scaled_actor']:.2%}) "
            f"full_valid={c['full_valid']}/{c['full_sampled']} ({r['full_valid_rate']:.2%}) "
            f"full_accepted={c['full_accepted']} plateau={c['plateau']}/{c['rounds']} ({r['plateau_rate']:.2%})")


def export_sampling(path):
    rows, totals = [], {}
    for f in sorted((path / "rounds").glob("*.json")):
        r = read(f)
        c = round_counts(r)
        rows.append(dict(step=r["step"], **c, **rates(c)))
        for k, v in c.items():
            totals[k] = totals.get(k, 0) + v
    table(path / "drd2_sampling.csv", rows)
    save(path / "drd2_sampling.json", dict(**totals, **rates(totals)))
    print(f"[DRD2 summary] {path.name} {format_counts(totals)}", flush=True)
