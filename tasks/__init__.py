"""Task factories. Load dependencies only for the selected task."""

from config import TABLES


def load_task(name, tiny=False, cfg=None):
    if name == "catechol":
        from .catechol import build_task
    elif name == "peptide":
        from .peptide import build_task

        return build_task(tiny=tiny)
    elif name == "drd2":
        from .drd2 import build_task
    elif name in TABLES:
        from .table import build_task

        return build_task(name)
    else:
        raise ValueError(f"Unknown TASK={name}")
    return build_task(tiny=tiny, cfg=cfg)
