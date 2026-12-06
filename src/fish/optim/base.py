"""An optimiser together with its own base learning rate, so schedules can scale several optimisers at once.
Signature for registered optimisers: fn(model, cfg: OptimCfg) -> list[OptGroup]."""

from dataclasses import dataclass
from typing import Any


@dataclass
class OptGroup:
    opt: Any
    base_lr: float


def set_lr(groups: list[OptGroup], mult: float) -> None:
    for g in groups:
        for pg in g.opt.param_groups:
            pg["lr"] = g.base_lr * mult
