"""Opt-in download. No network access during training."""

import os
from engine.ebase_config import MODELS, model_folder
from engine.files import verify


def main():
    from huggingface_hub import hf_hub_download

    task = os.getenv("TASK", "all").lower()
    if task != "all" and task not in MODELS:
        raise SystemExit("Set TASK=peptide, drd2 or all.")
    for name in MODELS if task == "all" else [task]:
        spec = MODELS[name]
        target = model_folder(name, use_override=task != "all")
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
