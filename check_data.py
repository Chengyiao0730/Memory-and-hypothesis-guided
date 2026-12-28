"""CPU integrity and consistency checks. No LLM or network access."""

import hashlib
from config import ROOT
from tasks.catechol.benchmark import check_data
from tasks.catechol import DATA_PATH
from tasks.table import Oracle, HPO
from engine.report import paired, read
import numpy as np


def check():
    if not __debug__:
        raise RuntimeError("Run without -O so that data checks stay enabled.")
    manifest = read(ROOT / "data" / "checksums.json")
    for name, digest in manifest.items():
        path = ROOT / "data" / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Bad bundled data: {name}")
    print(f"Verified {len(manifest)} data files.")
    models = read(ROOT / "models" / "ebase.json")
    for task, spec in models.items():
        folder = ROOT / "models" / spec["repo"].split("/")[-1]
        for fname, meta in spec["files"].items():
            if fname == spec["weight"]:
                continue
            path = folder / fname
            if hashlib.sha256(path.read_bytes()).hexdigest() != meta["sha256"]:
                raise ValueError(f"Bad tokenizer or metadata: {path}")
        print(f"{task}: EBase tokenizer OK")
    check_data(DATA_PATH)
    print('catechol 1227 rows SHA256 OK')
    for task, n in [('hplc', 1007), ('suzuki', 5760), ('svm', 2584), ('xgboost', 68248)]:
        oracle = Oracle(task)
        domain = oracle.domain
        assert len(set(domain.codes)) == n and len(domain.X) == n
        k = 5 if task in HPO else 10
        for seed in range(20):
            start = oracle.cold(seed, k)
            blocked = {o.x for o in start}
            assert len(blocked) == k
            assert start == oracle.cold(seed, k)
            if task in HPO:
                assert [o.x for o in start] == oracle.init[seed % 5].tolist()
                assert start == oracle.cold(seed + 5, k)
            else:
                assert max(o.y for o in start) <= np.median(oracle._scores)
        menu = domain.near(start[0].x, blocked)
        assert not set(menu) & blocked and len(menu) == 10
        oracle._scores[:] = np.nan
        assert domain.near(start[0].x, blocked) == menu
        print(task, n, 'unique codes. Checksum, starts, menu OK')
    rows = [dict(method=m, seed=s, RegretAUC=float(m == 'E0')) for s in range(20) for m in ('E0', 'E3')]
    for clustered in [True, False]:
        stat = next(paired(rows, ['RegretAUC'], clustered))
        assert stat['units'] == stat['wins'] == (5 if clustered else 20)
        assert stat['delta'] == stat['ci_low'] == stat['ci_high'] == -1
    print('Paired interval and direction checks OK')


if __name__ == '__main__':
    check()
