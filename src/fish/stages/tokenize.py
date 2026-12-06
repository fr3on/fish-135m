"""Tokenize stage: corpus/<group>.jsonl and heldout/<group>.jsonl -> <out>/<group>.bin (uint16, EOS after each document), heldout.pkl, eos.json, meta.json."""

import glob, json, os, pickle
from ..tokenization import Tokenizer


def _docs(path: str):
    with open(path) as f:
        for line in f:
            yield json.loads(line)["t"]


def tokenize_groups(
    tokenizer_dir: str, corpus_dir: str, heldout_dir: str, out: str, batch: int = 5000
) -> dict[str, int]:
    import numpy as np

    tk = Tokenizer(tokenizer_dir)
    os.makedirs(out, exist_ok=True)
    if tk.vocab_size > 65536:
        raise ValueError("vocabulary too large for uint16 files")
    json.dump({"eos": tk.eos_id}, open(f"{out}/eos.json", "w"))
    meta = {}
    for path in sorted(glob.glob(f"{corpus_dir}/*.jsonl")):
        group = os.path.basename(path)[:-6]
        n = 0
        buf: list[str] = []
        with open(f"{out}/{group}.bin", "wb") as f:

            def flush():
                nonlocal n, buf
                ids = np.fromiter(
                    (i for d in tk.encode_batch(buf) for i in (*d, tk.eos_id)), dtype=np.uint16
                )
                f.write(ids.tobytes())
                n += len(ids)
                buf = []

            for t in _docs(path):
                buf.append(t)
                if len(buf) == batch:
                    flush()
            if buf:
                flush()
        meta[group] = n
        print(group, "tokens(M)", n // 10**6, flush=True)
    json.dump(meta, open(f"{out}/meta.json", "w"))
    held = {}
    for path in sorted(glob.glob(f"{heldout_dir}/*.jsonl")):
        texts = list(_docs(path))
        held[os.path.basename(path)[:-6]] = {
            "ids": tk.encode_batch(texts),
            "bytes": [len(t.encode()) for t in texts],
        }
    pickle.dump(held, open(f"{out}/heldout.pkl", "wb"))
    return meta
