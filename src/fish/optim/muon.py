"""Muon for the 2-D weight matrices inside the transformer blocks, AdamW for the embeddings (tied with the output layer) and the norms.
Update rule follows the public modded-nanogpt implementation. Untested here: it must beat AdamW in an ablation before it is used."""

from ..config import OptimCfg
from ..registry import OPTIMIZERS
from .base import OptGroup


def _newton_schulz(g, steps: int = 5):
    """orthogonalise a matrix update"""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.bfloat16()
    x = x / (x.norm() + 1e-7)
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.T
    for _ in range(steps):
        m = x @ x.T
        x = a * x + (b * m + c * m @ m) @ x
    return (x.T if transposed else x).to(g.dtype)


def _make_muon(params, lr: float, momentum: float = 0.95):
    import torch

    class Muon(torch.optim.Optimizer):
        def __init__(self):
            super().__init__(params, dict(lr=lr, momentum=momentum))

        @torch.no_grad()
        def step(self):
            for g in self.param_groups:
                for p in g["params"]:
                    if p.grad is None:
                        continue
                    buf = self.state[p].setdefault("buf", torch.zeros_like(p.grad))
                    buf.mul_(g["momentum"]).add_(p.grad)
                    update = _newton_schulz(p.grad.add(buf, alpha=g["momentum"]))  # nesterov
                    p.add_(update, alpha=-g["lr"] * max(1.0, p.size(0) / p.size(1)) ** 0.5)

    return Muon()


@OPTIMIZERS.register("muon")
def build_muon(model, cfg: OptimCfg) -> list[OptGroup]:
    import torch

    is_matrix = lambda n, p: p.ndim == 2 and "embed_tokens" not in n
    mats = [p for n, p in model.named_parameters() if is_matrix(n, p)]
    rest = [p for n, p in model.named_parameters() if not is_matrix(n, p)]
    adam = torch.optim.AdamW(rest, lr=cfg.lr, betas=(0.9, 0.95), weight_decay=0.0, fused=True)
    return [OptGroup(_make_muon(mats, cfg.muon_lr), cfg.muon_lr), OptGroup(adam, cfg.lr)]
