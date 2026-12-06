"""One typed config is the single source of truth for a run. Files are TOML (standard library, no extra dependency).
Command-line overrides look like  train.tokens=1e9  or  optim.name=muon.  Unknown keys are errors, so a typo cannot silently change a run.
The resolved config and its hash are written into every run folder."""

from __future__ import annotations
import dataclasses, hashlib, json, tomllib
from dataclasses import dataclass, field
from typing import Any, get_type_hints


@dataclass
class DataCfg:
    dir: str = "bin/D"  # folder with <group>.bin files made by the tokenize stage
    seq: int = 1024
    mix: dict = field(
        default_factory=lambda: {
            "ar_web": 0.38,
            "arz": 0.07,
            "text_a": 0.03,
            "text_b": 0.02,
            "text_c": 0.03,
            "en_web": 0.47,
        }
    )
    mix_final: dict = field(
        default_factory=dict
    )  # mix for the last schedule.decay_frac of training (empty = same as mix)
    max_epochs: float = 4.0  # a group is never repeated more than this


@dataclass
class ModelCfg:
    name: str = "llama"  # a key in registry.MODELS
    vocab_size: int = 32000
    hidden_size: int = 768
    intermediate_size: int = 2048
    layers: int = 16
    heads: int = 12


@dataclass
class OptimCfg:
    name: str = "adamw"  # a key in registry.OPTIMIZERS
    lr: float = 6e-4
    weight_decay: float = 0.1
    muon_lr: float = 0.02


@dataclass
class ScheduleCfg:
    name: str = "wsd"  # a key in registry.SCHEDULES
    warmup: int = 500
    decay_frac: float = 0.1
    min_lr_frac: float = 0.1


@dataclass
class TrainCfg:
    tokens: float = 2e9
    bs_tokens: int = 262144
    micro_batch: int = 32
    seed: int = 0
    compile: bool = False
    eval_every: int = 1000
    save_every: int = 500
    init_from: str = ""  # path to a state dict (model.pt) to start from, e.g. to extend the context of a finished run


@dataclass
class Config:
    run: str = "run"
    data: DataCfg = field(default_factory=DataCfg)
    model: ModelCfg = field(default_factory=ModelCfg)
    optim: OptimCfg = field(default_factory=OptimCfg)
    schedule: ScheduleCfg = field(default_factory=ScheduleCfg)
    train: TrainCfg = field(default_factory=TrainCfg)


def _coerce(value: Any, typ):
    if typ is float:
        return float(value)
    if typ is int:
        f = float(value)
        if f != int(f):
            raise ValueError(f"expected an integer, got {value!r}")
        return int(f)
    if typ is bool:
        if isinstance(value, bool):
            return value
        if str(value).lower() in ("1", "true", "yes"):
            return True
        if str(value).lower() in ("0", "false", "no"):
            return False
        raise ValueError(f"expected true/false, got {value!r}")
    return value


def from_dict(cls, d: dict):
    hints = get_type_hints(cls)
    known = {f.name for f in dataclasses.fields(cls)}
    bad = set(d) - known
    if bad:
        raise KeyError(f"unknown key(s) {sorted(bad)} in {cls.__name__}; allowed: {sorted(known)}")
    kw = {}
    for k, v in d.items():
        t = hints[k]
        kw[k] = from_dict(t, v) if dataclasses.is_dataclass(t) else _coerce(v, t)
    return cls(**kw)


def apply_overrides(d: dict, overrides: list[str]) -> dict:
    for o in overrides:
        key, _, raw = o.partition("=")
        if not _:
            raise ValueError(f"override must look like a.b=value, got {o!r}")
        try:
            val = json.loads(raw)
        except json.JSONDecodeError:
            val = raw
        node = d
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = val
    return d


def load(path: str | None = None, overrides: list[str] | None = None) -> Config:
    d = tomllib.load(open(path, "rb")) if path else {}
    return from_dict(Config, apply_overrides(d, overrides or []))


def to_dict(cfg: Config) -> dict:
    return dataclasses.asdict(cfg)


def config_hash(cfg: Config) -> str:
    return hashlib.sha256(json.dumps(to_dict(cfg), sort_keys=True).encode()).hexdigest()[:12]
