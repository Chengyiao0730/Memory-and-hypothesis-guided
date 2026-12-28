"""Verify bundled files before training. No GPU, model weights or Planner needed."""
import hashlib
import runpy
from launcher import ROOT, modules, read


def check():
    manifest = read(ROOT / "data" / "checksums.json")
    for name, digest in manifest.items():
        path = ROOT / "data" / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Bad bundled data: {name}")
    print(f"Verified {len(manifest)} data files.")
    models = read(ROOT / "backends" / "ebase" / "models.json")
    for task, spec in models.items():
        folder = ROOT / "models" / spec["repo"].split("/")[-1]
        for fname, meta in spec["files"].items():
            if fname == spec["weight"]:
                continue
            path = folder / fname
            if hashlib.sha256(path.read_bytes()).hexdigest() != meta["sha256"]:
                raise ValueError(f"Bad tokenizer or metadata: {path}")
        print(f"{task}: EBase tokenizer OK")
    with modules("core") as directory:
        runpy.run_path(str(directory / "check_data.py"), run_name="__main__")


if __name__ == "__main__":
    check()
