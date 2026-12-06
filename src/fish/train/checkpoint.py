"""Save and restore everything needed to continue a run exactly where it stopped."""

import os


def save(path: str, model, groups, step: int, sampler_state, cfg_dict: dict) -> None:
    import torch

    torch.save(
        dict(
            model=model.state_dict(),
            opts=[g.opt.state_dict() for g in groups],
            step=step,
            sampler=sampler_state,
            cfg=cfg_dict,
        ),
        path + ".tmp",
    )
    os.replace(
        path + ".tmp", path
    )  # atomic: a crash while saving never corrupts the last good checkpoint


def load(path: str, model, groups, device: str):
    """returns (step, sampler_state) or None if there is no checkpoint"""
    import torch

    if not os.path.exists(path):
        return None
    c = torch.load(path, map_location=device)
    model.load_state_dict(c["model"])
    for g, state in zip(groups, c["opts"]):
        g.opt.load_state_dict(state)
    return c["step"], c["sampler"]
