"""Paired HPLC E3 comparison. Read two completed runs; never merge different protocols.

python hplc_compare.py OLD_MERGED NEW_MERGED
Compare separately merged E3 roots. Legacy -> local/design or local -> design.
"""
import csv
import math
from pathlib import Path
from statistics import fmean
import sys

from engine.report import read, table, paired

FIELDS = ("RegretAUC", "BSF15", "BSF25", "BSF", "Top5Rate", "Mean", "Top10",
          "PoolMean", "ActorPoolMean", "RegretAt25", "RegretAt50")
COST = ("OnlineCalls", "Plans", "Probes", "APIRequests", "PlannerSeconds", "Seconds")


def verify(a, b):
    ca, cb = (read(p/"protocol.json") for p in (a, b))
    ma, mb = (c.get("hplc_mode", "legacy") for c in (ca, cb))
    if (ma,mb) not in {("legacy","local"),("local","design"),("legacy","design")}:
        raise ValueError("Use legacy -> local/design or local -> design")
    for mode,cfg in [(ma,ca),(mb,cb)]:
        if mode in ("local","design") and cfg["protocol_version"] != f"transfer-2-hplc-{mode}-v1":
            raise ValueError(f"Unexpected protocol for {mode}")
        if mode=="design":
            from run import HPLC_DESIGN
            if cfg.get("hplc_design")!=HPLC_DESIGN:
                raise ValueError("Design parameters differ from this release")
    allowed = {"device", "seeds", "implementation", "protocol_version", "hplc_mode", "model", "hplc_design"}
    changed = sorted(k for k in (ca.keys() | cb.keys()) - allowed if ca.get(k) != cb.get(k))
    if changed:
        raise ValueError("Settings differ: " + ", ".join(changed))
    if (ca["task"] != "hplc" or ca["initial"] != 10 or ca["pool"] != 16 or ca["rounds"] != 50 or
            not ca.get("data_sha256") or (not ca.get("tiny") and not ca.get("revision"))):
        raise ValueError("Expected HPLC, 10 initial, 50 rounds, 16 candidates and model/data stamps")
    if ca.get("model") != cb.get("model") and not ca.get("revision"):
        raise ValueError("Models differ without comparable revisions.")
    if (ca["improvement"]["warmup_rounds"] != 15 or ca["improvement"]["planner_every"] != 5 or
            ca["improvement"]["probe_every"] != 5):
        raise ValueError("Expected the original 15/5/5 HPLC schedule.")
    arms = [read(r/"E3"/"arm.json") for r in (a,b)]
    if arms[0] != arms[1] or arms[0]["id"] != "E3":
        raise ValueError("E3 arm/Planner settings differ.")
    seeds = sorted(ca["seeds"])
    if not seeds or seeds != sorted(cb["seeds"]) or len(set(seeds)) != len(seeds):
        raise ValueError("Distinct matched seed sets required")
    if ca["preset"] == "paper" and seeds != list(range(20)):
        print("Subset/development seeds only; not a 0..19 result.")
    print("Separate runs:", ma, "->", mb, "| n =", len(seeds))
    for tag,c in (("old",ca),("new",cb)):
        print(tag,c["protocol_version"],c["implementation"])
    return seeds, ma, mb


def measure(folder):
    data = read(folder/"metrics.json")
    with (folder/"trajectory.csv").open(encoding="utf-8-sig",newline="") as f:
        traj = list(csv.DictReader(f))
    if (len(traj)!=50 or [int(t["step"]) for t in traj]!=list(range(1,51)) or
            data["OnlineCalls"]!=50 or data["Plans"]!=7 or data["Probes"]>7):
        raise ValueError("Unexpected trajectory or budget at " + str(folder))
    if any(int(t["probe"]) and int(t["step"]) not in range(20,51,5) for t in traj):
        raise ValueError("Probe outside schedule at " + str(folder))
    verify_stats = {
        "BSF":float(traj[-1]["BSF"]),
        "RegretAUC":fmean(float(t["Regret"]) for t in traj),
        "Probes":sum(int(t["probe"]) for t in traj),
        "Top5Rate":float(traj[-1]["Top5Rate"]),
        "RegretAt25":float(traj[24]["Regret"]),
        "RegretAt50":float(traj[49]["Regret"]),
    }
    if any(not math.isclose(x,data[k],abs_tol=1e-9) for k,x in verify_stats.items()):
        raise ValueError("Metrics/trajectory mismatch at " + str(folder))
    return dict(data, BSF15=float(traj[14]["BSF"]), BSF25=float(traj[24]["BSF"]))


def compare(a,b):
    seeds,ma,mb=verify(a,b)
    data=[]
    for s in seeds:
        dirs=[root/"E3"/f"seed_{s:03d}" for root in (a,b)]
        init=[read(d/"initial.json") for d in dirs]
        if init[0]!=init[1] or len(init[0])!=10:
            raise ValueError(f"Cold start differs at seed {s}")
        for method,d in zip(("A_original","B_variant"),dirs):
            data.append(dict(method=method,seed=s,**measure(d)))
    rows=list(paired(data,FIELDS,False))
    def means(f):
        return [fmean(item[f] for item in data[j::2]) for j in (0,1)]
    for r in rows:
        f=r['metric']
        r["original"],r["variant"]=means(f)
        ci="n/a" if r["ci_low"] is None else f"[{r['ci_low']:.6g}, {r['ci_high']:.6g}]"
        print(f"{f:14s} {r['original']:.6g} -> {r['variant']:.6g}   "
              f"delta={r['delta']:+.6g}  95% CI={ci}  W/T/L={r['wins']}/{r['ties']}/{r['losses']}")
    for field in COST:
        old,new=means(field)
        print(f"{field:14s} {old:.6g} -> {new:.6g}")
    stem = f"hplc_{ma}_vs_{mb}"
    table(b/(stem+"_paired.csv"),rows)
    table(b/(stem+"_per_seed.csv"),data)
    print("Primary = RegretAUC (lower). Deltas are variant minus original. "
          "Bootstrap unit: matched seed. Variant implementation differs by design.")


if __name__ == "__main__":
    if len(sys.argv)!=3:
        raise SystemExit("python hplc_compare.py OLD_MERGED NEW_MERGED")
    compare(*map(Path,sys.argv[1:]))

