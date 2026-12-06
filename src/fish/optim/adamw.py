from ..config import OptimCfg
from ..registry import OPTIMIZERS
from .base import OptGroup


@OPTIMIZERS.register("adamw")
def build_adamw(model, cfg: OptimCfg) -> list[OptGroup]:
    import torch

    decay = [p for p in model.parameters() if p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.ndim < 2]
    opt = torch.optim.AdamW(
        [
            dict(params=decay, weight_decay=cfg.weight_decay),
            dict(params=no_decay, weight_decay=0.0),
        ],
        lr=cfg.lr,
        betas=(0.9, 0.95),
        fused=True,
    )
    return [OptGroup(opt, cfg.lr)]
