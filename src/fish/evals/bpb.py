"""Bits per byte of any causal LM on our held-out text, so models with different tokenizers can be compared.
For each group two numbers are reported:
  raw  : the model reads the original text, bits are divided by the original UTF-8 bytes. Our model always reads Arabic text after normalisation
         (diacritics removed, alef forms merged), which throws information away for free, so this number favours ours.
  norm : every model reads the normalised text and bits are divided by the bytes of the normalised text: the like-for-like number.
Documents longer than the model's window are cut; the bytes counted are those of the text actually scored (decoded back for reference models).
For every group the per-document [bits, bytes] pairs are saved too (docs_raw, docs_norm), so confidence intervals can be computed later (fish.evals.bootstrap)."""

import glob, json, math, os
from ..plugins import load_builtin
from ..registry import NORMALIZERS


def load_heldout(folder: str) -> dict[str, list[str]]:
    out = {}
    for p in sorted(glob.glob(f"{folder}/*.jsonl")):
        with open(p) as f:
            out[os.path.basename(p)[:-6]] = [json.loads(l)["t"] for l in f]
    return out


def _nll_bits(
    scorer, texts: list[str], max_len: int, batch: int, decode=None
) -> tuple[float, int, int, list[list]]:
    """returns (total bits, bytes of scored text, documents cut, [bits, bytes] of each document in the input order)"""
    import torch

    prefix = scorer.prefix
    room = max_len - len(prefix)
    docs = []
    cut = 0
    for t in texts:
        ids = scorer.encode(t)
        if len(ids) > room:
            ids = ids[:room]
            cut += 1
            t = decode(ids) if decode else t[: len(t) * room // max(1, len(ids))]
        docs.append((ids, len(t.encode()), len(docs)))
    docs.sort(key=lambda d: len(d[0]))
    per_doc: list = [None] * len(docs)
    bits = 0.0
    nbytes = 0
    with torch.no_grad():
        for i in range(0, len(docs), batch):
            chunk = docs[i : i + batch]
            longest = max(len(d[0]) for d in chunk) + len(prefix)
            ids = torch.zeros(len(chunk), longest, dtype=torch.long)
            mask = torch.zeros(len(chunk), longest, dtype=torch.bool)
            for j, (d, _, _) in enumerate(chunk):
                row = prefix + d
                ids[j, : len(row)] = torch.tensor(row)
                mask[j, len(prefix) : len(row)] = True
            ids, mask = ids.to(scorer.device), mask.to(scorer.device)
            logits = scorer.model(input_ids=ids).logits.float()
            loss = torch.nn.functional.cross_entropy(
                logits[:, :-1].reshape(-1, logits.size(-1)),
                ids[:, 1:].reshape(-1),
                reduction="none",
            ).view(len(chunk), -1)
            doc_bits = (loss * mask[:, 1:]).sum(1) / math.log(2)
            for j, (_, b, k) in enumerate(chunk):
                per_doc[k] = [round(doc_bits[j].item(), 3), b]
            bits += doc_bits.sum().item()
            nbytes += sum(b for _, b, _ in chunk)
    return bits, nbytes, cut, per_doc


def measure(
    scorer, heldout: dict[str, list[str]], ours: bool, max_len: int = 1024, batch: int = 16
) -> dict:
    load_builtin()
    norm = NORMALIZERS.get("arabic")
    res = {}
    hf_decode = scorer.decode
    for g, texts in heldout.items():
        normed = [norm(t) for t in texts]
        raw_bytes = sum(len(t.encode()) for t in texts)
        norm_bytes = sum(len(t.encode()) for t in normed)
        if ours:  # our tokenizer normalises inside encode(), so one pass serves both byte bases
            bits, _, cut, per_doc = _nll_bits(scorer, texts, max_len, batch)
            res[g] = {
                "raw": bits / raw_bytes,
                "norm": bits / norm_bytes,
                "cut_docs": cut,
                "docs_raw": per_doc,
                "docs_norm": [[b, len(n.encode())] for (b, _), n in zip(per_doc, normed)],
            }
        else:
            b1, n1, c1, p1 = _nll_bits(scorer, texts, max_len, batch, hf_decode)
            b2, n2, c2, p2 = _nll_bits(scorer, normed, max_len, batch, hf_decode)
            res[g] = {
                "raw": b1 / n1,
                "norm": b2 / n2,
                "cut_docs": max(c1, c2),
                "docs_raw": p1,
                "docs_norm": p2,
            }
        print(g, {k: round(res[g][k], 3) for k in ("raw", "norm", "cut_docs")}, flush=True)
    return res


def run(scorer, heldout_dir: str, out: str, ours: bool, max_len: int = 1024) -> dict:
    result = {
        "model": scorer.name,
        "params_M": scorer.params_m,
        "max_len": max_len,
        "groups": measure(scorer, load_heldout(heldout_dir), ours, max_len),
    }
    json.dump(result, open(out, "w"), indent=1)
    return result
