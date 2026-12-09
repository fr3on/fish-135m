"""Confidence intervals on bits per byte, and on the difference between two models, by resampling documents.
Reads the per-document [bits, bytes] pairs that `fish bpb` saves. Paired differences resample the same documents for both models,
so they are much tighter than the intervals of the two losses. The intervals cover the choice of test documents only, not the
variation between training runs."""

import json

import numpy as np


def load_docs(path: str, group: str, mode: str = "norm") -> np.ndarray:
    """array of shape (documents, 2): bits and bytes of each document of `group`, mode 'raw' or 'norm'"""
    with open(path) as f:
        g = json.load(f)["groups"][group]
    return np.asarray(g[f"docs_{mode}"], dtype=float)


def _rates(docs: np.ndarray, idx: np.ndarray) -> np.ndarray:
    return docs[idx, 0].sum(axis=1) / docs[idx, 1].sum(axis=1)


def _resample(n: int, draws: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, (draws, n))


def bpb(docs: np.ndarray) -> float:
    return float(docs[:, 0].sum() / docs[:, 1].sum())


def interval(
    docs: np.ndarray, draws: int = 10000, seed: int = 0, level: float = 0.95
) -> tuple[float, float]:
    r = _rates(docs, _resample(len(docs), draws, seed))
    lo, hi = np.percentile(r, [50 * (1 - level), 50 * (1 + level)])
    return float(lo), float(hi)


def paired_difference(
    a: np.ndarray, b: np.ndarray, draws: int = 10000, seed: int = 0, level: float = 0.95
) -> tuple[float, float, float]:
    """bpb(a) - bpb(b) with its interval; the two arrays must hold the same documents in the same order"""
    if len(a) != len(b):
        raise ValueError("the two models were not scored on the same documents")
    idx = _resample(len(a), draws, seed)
    d = _rates(a, idx) - _rates(b, idx)
    lo, hi = np.percentile(d, [50 * (1 - level), 50 * (1 + level)])
    return bpb(a) - bpb(b), float(lo), float(hi)


def table(
    results: list[str], group: str, mode: str = "norm", draws: int = 10000, seed: int = 0
) -> str:
    """markdown: each model's bpb with its interval, and its paired difference to the first model"""
    docs = {p: load_docs(p, group, mode) for p in results}
    first = docs[results[0]]
    lines = [
        f"**{group}**, {mode}\n",
        "| result file | bpb | 95% interval | minus first model |",
        "|---|---|---|---|",
    ]
    for p, d in docs.items():
        lo, hi = interval(d, draws, seed)
        if d is first:
            diff = ""
        else:
            x, a, b = paired_difference(d, first, draws, seed)
            diff = f"{x:+.3f} ({a:+.3f} to {b:+.3f})"
        lines.append(f"| {p} | {bpb(d):.3f} | {lo:.3f} to {hi:.3f} | {diff} |")
    return "\n".join(lines) + "\n"
