"""Importing a part's module registers it. load_builtin() imports all built-in parts (it needs no GPU libraries; they are imported only when a part is built)."""


def load_builtin() -> None:
    from . import schedules, tokenization  # noqa: F401  (tokenization registers the text normalisers)
    from .models import llama  # noqa: F401
    from .optim import adamw, muon  # noqa: F401
    from .evals import tasks  # noqa: F401
