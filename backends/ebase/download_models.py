"""Opt-in download. No network access during training."""

import os
from pathlib import Path
from config import MODELS, ROOT
from engine.files import verify


def main():
    from huggingface_hub import hf_hub_download

    task = os.getenv("TASK", "all").lower()
    for name in MODELS if task == "all" else [task]:
        spec = MODELS[name]
        target = ROOT.parents[1] / "models" / spec["repo"].split("/")[1]
        if task != "all" and os.getenv("MODEL_DIR"):
            target = Path(os.environ["MODEL_DIR"]).expanduser()
        print("Preparing", name, spec["repo"], target, flush=True)
        for file in spec["files"]:
            if not (target / file).is_file():
                hf_hub_download(
                    repo_id=spec["repo"],
                    filename=file,
                    revision=spec["revision"],
                    local_dir=str(target),
                )
        verify(name, target)
        print("Verified", name, flush=True)


if __name__ == "__main__":
    main()
