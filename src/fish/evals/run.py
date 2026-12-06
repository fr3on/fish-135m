"""Run benchmark tasks with any Scorer. acc = highest total log-probability; acc_norm = highest per character."""

import json
from ..plugins import load_builtin
from ..registry import TASKS
from .scoring import Scorer


def accuracy(scorer: Scorer, examples) -> dict:
    ok = ok_norm = 0
    for e in examples:
        s = scorer.score(e.context, e.choices)
        n = [v / max(1, len(c)) for v, c in zip(s, e.choices)]
        ok += int(max(range(len(s)), key=s.__getitem__) == e.gold)
        ok_norm += int(max(range(len(n)), key=n.__getitem__) == e.gold)
    chance = sum(1 / len(e.choices) for e in examples) / len(examples)
    return {
        "n": len(examples),
        "acc": round(ok / len(examples), 4),
        "acc_norm": round(ok_norm / len(examples), 4),
        "chance": round(chance, 3),
    }


def run_tasks(scorer: Scorer, tasks: list[str], limit: int = 0, out: str | None = None) -> dict:
    load_builtin()
    result = {"model": scorer.name, "params_M": scorer.params_m}
    for t in tasks:
        result[t] = accuracy(scorer, TASKS.get(t)(limit))
        print(t, result[t], flush=True)
    if out:
        json.dump(result, open(out, "w"), indent=1, ensure_ascii=False)
    return result
