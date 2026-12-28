"""python transfer_report.py NEW_DIRECTORY HPLC SUZUKI SVM XGBOOST"""
import runpy
import sys
from pathlib import Path
from launcher import modules, read, identify

if __name__ == "__main__":
    if len(sys.argv) != 6:
        raise SystemExit(__doc__)
    family = {identify(read(Path(arg) / "protocol.json")) for arg in sys.argv[2:]}
    if len(family) != 1 or not family <= {"core","transfer_v3"}:
        raise ValueError("Use four results from the same transfer backend.")
    with modules(family.pop()) as directory:
        runpy.run_path(str(directory / "transfer_report.py"), run_name="__main__")
