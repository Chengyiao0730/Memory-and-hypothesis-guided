"""Experiment resolution. Reserve the offline actor evaluation for Catechol."""
import os

import config

ONLINE = ("E0", "E1", "E2", "E3")


def select(value):
    items = value if isinstance(value, (list, tuple)) else value.split(',')
    names = list(dict.fromkeys(i.strip() for i in items))
    valid = set(ONLINE)
    if config.TASK == 'catechol':
        valid.update(('E4', 'E13'))
    if not names or not set(names) <= valid or ('E13' in names and len(names) > 1):
        raise ValueError(f'{config.TASK} supports {sorted(valid)}. Run E13 separately.')
    return names


def planner_service(name):
    """Use the legacy config schema and allow v1 launchers to override endpoints."""
    from .planner import validate_service
    alt = name == 'E4'
    profile = 'large' if alt else 'small'
    entry = config.PLANNERS[profile]
    # Never copy arbitrary config entries (e.g. a token) into arm.json.
    allowed = {'base_url', 'model', 'key_env', 'require_key'} | set(config.PLANNER_OPTIONS)
    if set(entry) - allowed:
        raise ValueError(f'Unknown PLANNERS[{profile}] fields. Use key_env for authentication.')
    service = {**config.PLANNER_OPTIONS, **entry}
    main_url = os.getenv('PLANNER_BASE_URL') or config.PLANNERS['small']['base_url']
    url = (os.getenv('E4_BASE_URL') or entry['base_url'] or main_url) if alt else main_url
    model = os.getenv('E4_MODEL' if alt else 'PLANNER_MODEL') or entry['model']
    service.update(base_url=url.strip().rstrip('/'), model=model.strip())
    if not os.getenv(service['key_env']) and os.getenv('PLANNER_API_KEY'):
        service['key_env'] = 'PLANNER_API_KEY'
    if not service['base_url'] or not service['model']:
        raise ValueError(f'{name} needs base_url and model in config.py PLANNERS["{profile}"].')
    validate_service(service)
    return service


def specification(name, tiny):
    arm = dict(id=name, memory=name in ('E1','E3','E4'), raw=False, overrides={},
               planner=name in ('E2','E3','E4'), random_probe=False, mode='adaptive')
    if name == 'E1' and config.TASK != 'catechol':
        arm['mode'] = 'fixed'
    if name == 'E13':
        arm.update(source_experiment=config.SOURCE_EXPERIMENT, draws=config.E13_DRAWS)
    if arm['planner']:
        arm['service'] = dict(mock=True, model='offline-mock') if tiny else planner_service(name)
    return arm
