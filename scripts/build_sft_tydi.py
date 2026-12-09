"""Arabic reading-comprehension SFT data from TyDi QA GoldP (google-research-datasets/tydiqa, secondary_task, Apache-2.0).
Human-written questions over Arabic Wikipedia passages; the answer is a span of the passage.

prompt   = "السياق: <passage window>\nالسؤال: <question>\nالجواب:"      response = the answer span
Writes <out>_train.jsonl and <out>_eval.jsonl (the official validation split, never trained on).

Rules, as in build_tydi_train.py: a train row is dropped if its passage or its article title also occurs in validation.
The passage is cut to a window of at most --window characters that contains the answer. Pre-training used Arabic Wikipedia,
so the model may have seen the passages; the questions and answers it has not.
usage: python scripts/build_sft_tydi.py --out data/tydi_ar [--window 1200]
"""

import argparse, io, json, random, urllib.request

import pyarrow.parquet as pq

BASE = "https://huggingface.co/api/datasets/google-research-datasets/tydiqa/parquet/secondary_task/{}/0.parquet"


def load(split):
    """Arabic rows of one split as a list of dicts"""
    table = pq.read_table(io.BytesIO(urllib.request.urlopen(BASE.format(split)).read()))
    return [r for r in table.to_pylist() if r["id"].startswith("arabic")]


def window(ctx, start, alen, size):
    if len(ctx) <= size:
        return ctx
    s = max(0, min(start - size // 4, len(ctx) - size))
    return ctx[s : s + size]


def rows(src, size, banned_titles=(), banned_ctx=()):
    out, drop = [], 0
    for r in src:
        if r["title"] in banned_titles or r["context"] in banned_ctx:
            drop += 1
            continue
        a, st = r["answers"]["text"][0], int(r["answers"]["answer_start"][0])
        ctx = window(r["context"], st, len(a), size)
        if a not in ctx:
            drop += 1
            continue
        out.append(
            {
                "prompt": f"السياق: {ctx}\nالسؤال: {r['question']}\nالجواب:",
                "response": a,
                "answers": list(r["answers"]["text"]),
                "id": r["id"],
            }
        )
    return out, drop


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--window", type=int, default=1200)
    a = ap.parse_args()
    tr, va = load("train"), load("validation")
    ev, d_ev = rows(va, a.window)
    tt, tc = {r["title"] for r in va}, {r["context"] for r in va}
    train, d_tr = rows(tr, a.window, tt, tc)
    random.Random(0).shuffle(train)
    for name, data in (("train", train), ("eval", ev)):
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


if __name__ == "__main__":
    main()
