"""python compare.py OUTPUT_NAME runs/EBase_all runs/E0_all runs/E3_all"""
import os
import runpy
from launcher import absolute, defaults, modules

if __name__ == "__main__":
    os.environ["OUTPUT_DIR"] = str(absolute(os.getenv("OUTPUT_DIR") or defaults()["OUTPUT_DIR"]))
    with modules("ebase") as directory:
        runpy.run_path(str(directory / "compare.py"), run_name="__main__")
