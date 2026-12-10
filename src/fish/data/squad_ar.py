"""Fine-tune data from Arabic SQuAD (Mozannar et al. 2019: SQuAD v1.1 train, machine translated; Hugging Face Mostafa3zazi/Arabic_SQuAD).

The same prompt as `fish data tydi-sft` (--format ctxq or qctxq). The translation leaves artifacts that the real Arabic text does not have:
a detached alef ("حرف ا محدد ا" for "حرفا محددا") and spaces before punctuation. They are repaired, the answer is searched again
in the repaired passage, and rows where it cannot be found are dropped. Passages that share an 8-word run with an XQuAD passage are dropped,
so the XQuAD test stays clean. Licence: SQuAD is CC BY-SA 4.0; the translated copy on Hugging Face carries no licence of its own.

usage: fish data squad-ar --out data/squad_ar [--format ctxq] [--window 1200] [--limit N]
"""

import argparse, io, json, random, re, urllib.request

from .tydi_sft import FORMATS, grams, load_xquad, window

URL = (
    "https://huggingface.co/api/datasets/Mostafa3zazi/Arabic_SQuAD/parquet/default/train/0.parquet"
)
DETACHED = re.compile(r"(?<=[ء-ي]) ا(?=[\s،.؟:؛)\"]|$)")
BEFORE_PUNCT = re.compile(r"\s+([،.؟:؛!)])")


def clean(t: str) -> str:
    t = DETACHED.sub("ا", t)
    t = BEFORE_PUNCT.sub(r"\1", t)
    return re.sub(r"\(\s+", "(", t).strip()


def load_clean():
    """cleaned rows {context, question, answer, start, id} without XQuAD-overlapping passages, and the drop counts"""
    import pyarrow.parquet as pq

    src = pq.read_table(io.BytesIO(urllib.request.urlopen(URL).read())).to_pylist()
    xg = frozenset()
    for r in load_xquad():
        xg |= grams(r["context"])
    out, why, seen = [], {"overlap_xquad": 0, "answer_lost": 0}, {}
    for r in src:
        ctx = clean(r["context"])
        if ctx not in seen:
            seen[ctx] = bool(grams(ctx) & xg)
        if seen[ctx]:
            why["overlap_xquad"] += 1
            continue
        ans = clean(r["text"])
        st = ctx.find(ans) if ans else -1
        if st < 0:
            why["answer_lost"] += 1
            continue
        out.append(
            {
                "context": ctx,
                "question": clean(r["question"]),
                "answer": ans,
                "start": st,
                "id": r["index"],
            }
        )
    return out, why


def main(argv=None):
    ap = argparse.ArgumentParser(prog="fish data squad-ar")
    ap.add_argument("--out", required=True)
    ap.add_argument("--window", type=int, default=1200)
    ap.add_argument("--format", choices=sorted(FORMATS), default="ctxq")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    rows, why = load_clean()
    out = [
        {
            "prompt": FORMATS[a.format].format(
                ctx=window(r["context"], r["start"], len(r["answer"]), a.window), q=r["question"]
            ),
            "response": r["answer"],
            "answers": [r["answer"]],
            "id": r["id"],
        }
        for r in rows
    ]
    random.Random(0).shuffle(out)
    if a.limit:
        out = out[: a.limit]
    with open(f"{a.out}_train.jsonl", "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"arabic squad: kept {len(out)}; dropped {why}")
    print("example:", out[0]["prompt"][-200:].replace("\n", " | "), "->", out[0]["response"])
