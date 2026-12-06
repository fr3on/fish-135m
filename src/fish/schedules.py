"""Learning-rate schedules. Each returns a multiplier (0..1) applied to the base learning rate at a given step.
Signature for registered schedules: fn(step, total_steps, cfg: ScheduleCfg) -> float."""

import math
from .config import ScheduleCfg
from .registry import SCHEDULES


def _warmup(step: int, cfg: ScheduleCfg) -> float | None:
    return (step + 1) / cfg.warmup if step < cfg.warmup else None


@SCHEDULES.register("wsd")
def wsd(step: int, total: int, cfg: ScheduleCfg) -> float:
    """warm up, stay flat, then decay linearly to min_lr_frac over the last decay_frac of steps"""
    w = _warmup(step, cfg)
    if w is not None:
        return w
    decay_start = int(total * (1 - cfg.decay_frac))
    if step < decay_start:
        return 1.0
    return 1.0 - (1.0 - cfg.min_lr_frac) * (step - decay_start) / max(1, total - decay_start)


@SCHEDULES.register("cosine")
def cosine(step: int, total: int, cfg: ScheduleCfg) -> float:
    w = _warmup(step, cfg)
    if w is not None:
        return w
    progress = (step - cfg.warmup) / max(1, total - cfg.warmup)
    return cfg.min_lr_frac + (1 - cfg.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * progress))
