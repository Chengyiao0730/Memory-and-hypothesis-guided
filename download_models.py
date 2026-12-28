"""Download only the two pinned EBase checkpoints. TASK=peptide, drd2 or all."""
import os
import runpy
from launcher import absolute, defaults, modules

if __name__ == "__main__":
    task = os.getenv("TASK", "all").lower()
    if task not in {"all", "peptide", "drd2"}:
        raise SystemExit("Set TASK=peptide, drd2 or all.")
    folder = os.getenv("EBASE_MODEL_DIR") or defaults()["EBASE_MODEL_DIR"]
    os.environ.pop("MODEL_DIR", None)
    if folder and task != "all":
        os.environ["MODEL_DIR"] = str(absolute(folder))
    with modules("ebase") as directory:
        runpy.run_path(str(directory / "download_models.py"), run_name="__main__")
