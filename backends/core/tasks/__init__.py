def load_task(name, tiny=False, cfg=None):
    if name=='catechol':
        from .catechol import build_task
        return build_task(tiny, cfg)
    from .table import build_task
    return build_task(name)
