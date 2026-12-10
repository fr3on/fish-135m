"""Arabic reading-comprehension SFT data from TyDi QA GoldP (google-research-datasets/tydiqa, secondary_task, Apache-2.0).
Human-written questions over Arabic Wikipedia passages; the answer is a span of the passage.

prompt   = "السياق: <passage window>\nالسؤال: <question>\nالجواب:"      response = the answer span
Writes <out>_train.jsonl and <out>_eval.jsonl (the official validation split, never trained on).

Rules, as in `fish data tydi-cite`: a train row is dropped if its passage or its article title also occurs in validation.
The passage is cut to a window of at most --window characters that contains the answer. Pre-training used Arabic Wikipedia,
so the model may have seen the passages; the questions and answers it has not.
usage: fish data tydi-sft --out data/tydi_ar [--window 1200]
"""

import argparse, io, json, random, re, urllib.request


BASE = "https://huggingface.co/api/datasets/google-research-datasets/tydiqa/parquet/secondary_task/{}/0.parquet"


XQUAD = "https://huggingface.co/api/datasets/google/xquad/parquet/xquad.ar/validation/0.parquet"
FORMATS = {
    # passage first, then the question (the default)
    "ctxq": "السياق: {ctx}\nالسؤال: {q}\nالجواب:",
    # the question before the passage as well, so the model reads the passage knowing what to look for
    "qctxq": "السؤال: {q}\nالسياق: {ctx}\nالسؤال: {q}\nالجواب:",
}


def grams(text, n=8):
    w = re.findall(r"\w+", text.lower())
    return {" ".join(w[i : i + n]) for i in range(max(0, len(w) - n + 1))}


def load_xquad():
    """XQuAD Arabic (1,190 questions, translated SQuAD, never trained on) in the same row layout"""
    import pyarrow.parquet as pq

    table = pq.read_table(io.BytesIO(urllib.request.urlopen(XQUAD).read()))
    return [dict(r, title=r["id"]) for r in table.to_pylist()]


def load(split, lang="arabic"):
    """rows of one language of one split as a list of dicts"""
    import pyarrow.parquet as pq

    table = pq.read_table(io.BytesIO(urllib.request.urlopen(BASE.format(split)).read()))
    return [r for r in table.to_pylist() if r["id"].startswith(lang)]


def window(ctx, start, alen, size):
    if len(ctx) <= size:
        return ctx
    s = max(0, min(start - size // 4, len(ctx) - size))
    return ctx[s : s + size]


def rows(src, size, fmt, banned_titles=(), banned_ctx=(), banned_grams=frozenset()):
    out, drop = [], 0
    for r in src:
        if r["title"] in banned_titles or r["context"] in banned_ctx:
            drop += 1
            continue
        if banned_grams and grams(r["context"]) & banned_grams:
            drop += 1
            continue
        a, st = r["answers"]["text"][0], int(r["answers"]["answer_start"][0])
        ctx = window(r["context"], st, len(a), size)
        if a not in ctx:
            drop += 1
            continue
        out.append(
            {
                "prompt": FORMATS[fmt].format(ctx=ctx, q=r["question"]),
                "response": a,
                "answers": list(r["answers"]["text"]),
                "id": r["id"],
            }
        )
    return out, drop


def main(argv=None):
    ap = argparse.ArgumentParser(prog="fish data tydi-sft")
    ap.add_argument("--out", required=True)
    ap.add_argument("--window", type=int, default=1200)
    ap.add_argument("--format", choices=sorted(FORMATS), default="ctxq")
    ap.add_argument(
        "--xquad",
        action="store_true",
        help="also write <out>_xquad.jsonl and drop train passages that share an 8-word run with an XQuAD passage",
    )
    a = ap.parse_args(argv)
    tr, va = load("train"), load("validation")
    ev, d_ev = rows(va, a.window, a.format)
    tt, tc = {r["title"] for r in va}, {r["context"] for r in va}
    xg, outs = frozenset(), [("eval", ev)]
    if a.xquad:
        xq = load_xquad()
        for r in xq:
            xg |= grams(r["context"])
        xrows, d_x = rows(xq, a.window, a.format)
        outs.append(("xquad", xrows))
        print(f"xquad arabic {len(xq)} -> kept {len(xrows)} (dropped {d_x})")
    train, d_tr = rows(tr, a.window, a.format, tt, tc, xg)
    outs.insert(0, ("train", train))
    random.Random(0).shuffle(train)
    for name, data in outs:
        with open(f"{a.out}_{name}.jsonl", "w", encoding="utf-8") as f:
            for r in data:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(
        f"arabic train rows {len(tr)} -> kept {len(train)} (dropped {d_tr}: shared title/passage with validation, or answer not in window)"
    )
    print(f"arabic validation rows {len(va)} -> kept {len(ev)} (dropped {d_ev})")
    print(
        f"mean answer length {sum(len(r['response']) for r in train) / len(train):.0f} chars; example:\n",
        train[0]["prompt"][-160:],
        "->",
        train[0]["response"],
    )
