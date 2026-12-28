import csv
import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path
from config import MODELS


def sha(path):
    dig = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            dig.update(chunk)
    return dig.hexdigest()


def verify(task, folder, weights=True):
    spec = MODELS[task]
    for name, meta in spec["files"].items():
        if name == spec["weight"] and not weights:
            continue
        f = folder / name
        if not f.is_file():
            raise FileNotFoundError(
                f"Missing {f}. Run TASK={task} python download_models.py or set MODEL_DIR."
            )
        if f.stat().st_size != meta["size"] or sha(f) != meta["sha256"]:
            raise ValueError(f"Unexpected {f}. Expected {spec['repo']} @ {spec['revision']}.")
    return spec["files"][spec["weight"]]["sha256"] if weights else None


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    os.replace(tmp, path)


def table(path, rows):
    rows = list(rows)
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


@contextmanager
def lock(root):
    import fcntl

    root.mkdir(exist_ok=True, parents=True)
    with (root / ".run.lock").open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise RuntimeError(f"Another worker owns {root}") from e
        yield
