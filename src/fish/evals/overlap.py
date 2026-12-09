"""How much of each held-out document appears word-for-word in the tokenised training data.
A window is `window` (13) consecutive token ids, about eight Arabic words. Per document we report the share of its windows that occur
anywhere in the training files, so a test set can be checked, and cut down to its clean documents, before a loss is reported on it.
The training files are the uint16 <group>.bin files written by `fish tokenize`. Workers are forked, so this runs on Linux and macOS."""

import glob, json, multiprocessing, os
from typing import Callable

import numpy as np

WINDOW = 13
CHUNK = 1 << 26  # tokens per job
TABLE_BITS = 28  # prefilter: a bit table over the low bits of the window hashes
_MULT = np.uint64(1000003)

_query = np.zeros(
    0, np.uint64
)  # sorted unique hashes of the test windows, shared with the workers by fork
_table = np.zeros(0, bool)


def window_hashes(ids, window: int = WINDOW) -> np.ndarray:
    """one 64-bit hash for every run of `window` consecutive ids"""
    a = np.asarray(ids, dtype=np.uint64)
    n = len(a) - window + 1
    if n <= 0:
        return np.zeros(0, np.uint64)
    h = np.zeros(n, np.uint64)
    for j in range(window):
        h = h * _MULT + a[j : j + n]
    return h


def load_heldout(
    folder: str, encode: Callable[[str], list[int]], window: int = WINDOW
) -> dict[str, list[np.ndarray]]:
    """folder/<set>.jsonl with {"t": text} per line -> window hashes of every document of every set"""
    out = {}
    for path in sorted(glob.glob(f"{folder}/*.jsonl")):
        with open(path, encoding="utf-8") as f:
            out[os.path.basename(path)[:-6]] = [
                window_hashes(encode(json.loads(line)["t"]), window) for line in f
            ]
    return out


def _mask() -> np.uint64:
    return np.uint64((1 << TABLE_BITS) - 1)


def _scan(job: tuple[str, int, int, int]) -> np.ndarray:
    """test-window hashes that occur in tokens [start, end) of one training file"""
    path, start, end, window = job
    tokens = np.memmap(path, dtype=np.uint16, mode="r")
    h = window_hashes(np.asarray(tokens[start : min(end + window - 1, len(tokens))]), window)
    hit = h[_table[(h & _mask()).astype(np.int64)]]
    if len(hit) == 0:
        return np.zeros(0, np.uint64)
    i = np.minimum(np.searchsorted(_query, hit), len(_query) - 1)
    return np.unique(hit[_query[i] == hit])


def found_in_training(
    bins_dir: str, query: np.ndarray, window: int = WINDOW, workers: int = 8
) -> np.ndarray:
    """which of the sorted unique `query` hashes occur in any <bins_dir>/*.bin"""
    global _query, _table
    _query = query
    _table = np.zeros(1 << TABLE_BITS, bool)
    _table[(query & _mask()).astype(np.int64)] = True
    jobs = []
    for path in sorted(glob.glob(f"{bins_dir}/*.bin")):
        n = os.path.getsize(path) // 2
        jobs += [(path, s, min(s + CHUNK, n), window) for s in range(0, n, CHUNK)]
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        hits = list(pool.imap_unordered(_scan, jobs, chunksize=1))
    return np.unique(np.concatenate(hits)) if hits else np.zeros(0, np.uint64)


def overlap_fractions(hashes: dict[str, list[np.ndarray]], found: np.ndarray) -> dict[str, list]:
    """per document, the share of its windows that are in `found`"""
    return {
        name: [float(np.isin(h, found).mean()) if len(h) else 0.0 for h in docs]
        for name, docs in hashes.items()
    }


def summarise(fractions: list[float]) -> dict:
    fr = np.asarray(fractions)
    return {
        "docs": len(fr),
        "mean_overlap": round(float(fr.mean()), 4),
        "share_docs_over_50pct": round(float((fr > 0.5).mean()), 4),
        "share_docs_under_2pct": round(float((fr < 0.02).mean()), 4),
        "share_docs_zero": round(float((fr == 0).mean()), 4),
    }


def write_clean_sets(
    heldout_dir: str, fractions: dict[str, list], out_dir: str, threshold: float = 0.02
) -> dict[str, int]:
    """<out_dir>/<set>_clean.jsonl with the documents whose overlap is under `threshold`; sets with fewer than 50 are skipped"""
    os.makedirs(out_dir, exist_ok=True)
    kept = {}
    for name, fr in fractions.items():
        with open(f"{heldout_dir}/{name}.jsonl", encoding="utf-8") as f:
            texts = [json.loads(line)["t"] for line in f]
        keep = [t for t, x in zip(texts, fr) if x < threshold]
        if len(keep) < 50:
            continue
        with open(f"{out_dir}/{name}_clean.jsonl", "w", encoding="utf-8") as f:
            for t in keep:
                f.write(json.dumps({"t": t}, ensure_ascii=False) + "\n")
        kept[name] = len(keep)
    return kept


def run(
    heldout_dir: str,
    bins_dir: str,
    tokenizer_dir: str,
    out: str,
    window: int = WINDOW,
    workers: int = 8,
    clean_dir: str = "",
) -> dict:
    from ..tokenization import Tokenizer

    hashes = load_heldout(heldout_dir, Tokenizer(tokenizer_dir).encode, window)
    query = np.unique(np.concatenate([h for docs in hashes.values() for h in docs]))
    found = found_in_training(bins_dir, query, window, workers)
    fractions = overlap_fractions(hashes, found)
    result = {
        "window": window,
        "sets": {n: summarise(fr) for n, fr in fractions.items()},
        "per_doc": fractions,
    }
    json.dump(result, open(out, "w"), indent=1)
    if clean_dir:
        result["clean_sets"] = write_clean_sets(heldout_dir, fractions, clean_dir)
    for name, s in result["sets"].items():
        print(name, s, flush=True)
    return result
