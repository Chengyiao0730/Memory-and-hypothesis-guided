"""Optional per-step IPO rollback for DRD2. No global hooks persist between rounds."""

from copy import deepcopy
import torch
from . import learning
from .report import save


class _Stop(Exception):
    pass


def guarded(lm, prompts, answers, pairs, cfg, path, step, optimizer=None):
    _path = path / "guard"
    _i = step
    if not pairs:
        save(_path / f"{_i:04d}.json", dict(step=_i, accepted=0, empty=True))
        return []
    if isinstance(prompts, str):
        prompts = [prompts] * len(answers)
    assert len(prompts) == len(answers) and 0 < len(pairs) <= cfg["pair_batch"]
    if any(prompts[w] != prompts[l] for w, l, _ in pairs):
        raise ValueError("Cross-prompt preference pair")
    ids = sorted(set(v for a, b, z in pairs for v in (a, b)))
    index = {k: j for j, k in enumerate(ids)}
    sub = [(index[a], index[b], z) for a, b, z in pairs]
    groups = {}
    for j in ids:
        groups.setdefault(prompts[j], []).append(j)

    def measure_logp():
        if len(groups) == 1:
            return lm.logp(prompts[ids[0]], [answers[j] for j in ids])
        values = {}
        for prompt, split in groups.items():
            out = lm.logp(prompt, [answers[j] for j in split])
            values.update(zip(split, out.unbind()))
        return torch.stack([values[j] for j in ids])

    actor = lm.adapters("actor")
    opt = (
        optimizer
        if optimizer is not None
        else torch.optim.AdamW(actor.parameters(), lr=cfg["actor_lr"], weight_decay=0.0)
    )
    # Persisted Adam moments must roll back along with a rejected parameter update.
    opt_state = deepcopy(opt.state_dict()) if optimizer is not None else None
    limit = cfg["drd2_fixed"]["limit"]
    window = cfg["drd2_fixed"]["window"]
    with torch.no_grad():
        lm.use(None)
        ref = measure_logp().detach()

    @torch.no_grad()
    def measure():
        lm.use("actor")
        lp = measure_logp().detach()
        diff = lp - ref
        winners = diff[[a for a, b, z in sub]]
        losers = diff[[b for a, b, z in sub]]
        return dict(
            drift=winners.abs().mean().item(),
            win=winners.mean().item(),
            lose=losers.mean().item(),
            loss=learning.ipo_loss(lp, ref, sub, cfg["ipo_beta"]).item(),
        )

    checks = [measure()]
    train_losses = []
    saved = [p.detach().clone() for p in actor.parameters()]

    @torch.no_grad()
    def post(*args):
        nonlocal opt_state
        z = measure()
        vals = [q["drift"] for q in checks[1:]] + [z["drift"]]
        z["rolling"] = sum(vals[-window:]) / min(window, len(vals))
        z["accept"] = z["rolling"] <= limit
        # Accept only loss-reducing updates that meet the rolling bound or reduce drift.
        z["accept"] = (z["accept"] or z["drift"] < checks[-1]["drift"]) and z["loss"] < checks[-1]["loss"]
        checks.append(z)
        if not z["accept"]:
            for p, old in zip(actor.parameters(), saved):
                p.copy_(old)
            raise _Stop
        for p, old in zip(actor.parameters(), saved):
            old.copy_(p)
        if optimizer is not None:
            opt_state = deepcopy(opt.state_dict())
        lm.use("actor", train=True)

    handle = opt.register_step_post_hook(post)
    try:
        learning.ipo(lm, prompts, answers, pairs, cfg, optimizer=opt, trace=train_losses)
    except _Stop:
        if opt_state is not None:
            opt.load_state_dict(opt_state)
    finally:
        handle.remove()
        opt.zero_grad(set_to_none=True)
        lm.use("actor")
    n = sum(int(z["accept"]) for z in checks[1:])
    assert len(checks) == len(train_losses) + 1
    save(
        _path / f"{_i:04d}.json",
        dict(step=_i, accepted=n, empty=False, limit=limit, window=window, checks=checks),
    )
    return [v.item() for v in train_losses[:n]]
