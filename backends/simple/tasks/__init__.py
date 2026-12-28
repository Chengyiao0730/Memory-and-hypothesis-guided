"""Task registry for unified GGOLLuM (catechol / peptide / drd2)."""


def load_task(name, tiny=False, cfg=None):
    key = name.strip().lower()
    if key == "catechol":
        from .catechol import build_task
        return build_task(tiny=tiny, cfg=cfg)
    if key == "peptide":
        from .peptide import build_task
        return build_task(tiny=tiny)
    if key == "drd2":
        from .drd2 import build_task
        return build_task(tiny=tiny, cfg=cfg)
    raise ValueError(f"Unknown task: {name!r}. Choose from 'catechol', 'peptide', 'drd2'.")
