"""Citation fine-tune examples from TyDi QA GoldP (Arabic and English) and Arabic SQuAD, in the format of `fish cite`:
numbered passages, a question, and the reply  ANSWER: <short answer> | SOURCE: [n]  or  ANSWER: NOT FOUND | SOURCE: none.

Each example has the gold passage and five other passages (about half near misses found by TF-IDF on the question, the rest random),
none of them containing a gold answer and none with the title of the gold passage; with probability --absent the gold passage is
removed and the reply is NOT FOUND. TyDi rows that share an article title or passage with the validation split are dropped, so the
pilot questions of `fish cite` (TyDi validation) are never trained on. Passages are cut to --window characters around the answer.
Writes <out>.jsonl with prompt/response rows for `fish sft` (use --max-len 2048).

usage: fish data cite-sft --out data/cite_mix [--n-tydi-ar 3500 --n-squad-ar 3500 --n-tydi-en 3000 --absent 0.15]
"""

import argparse, json, random

NOT_FOUND = "ANSWER: NOT FOUND | SOURCE: none"


def make_example(
    rng, row, pool_idx, pool, near, passages_per_prompt=6, absent=0.15, prompt_for=None
):
    """one prompt/response pair. row: {passage, question, answer, title}; pool: list of {passage, title}; near: candidate indexes
    into pool ordered by similarity to the question (may be empty). Returns None when there are not enough distractors."""
    gold = row["answer"].lower()

    def ok(j):
        o = pool[j]
        return o["title"] != row["title"] and gold not in o["passage"].lower()

    n = passages_per_prompt - 1
    picks = [j for j in near if ok(j)][:25]
    chosen = rng.sample(picks, min(len(picks), 3)) if len(picks) >= 3 else []
    for j in rng.sample(range(len(pool)), min(len(pool), 60)):
        if len(chosen) >= n:
            break
        if j not in chosen and ok(j):
            chosen.append(j)
    if len(chosen) < n:
        return None
    ps = [pool[j]["passage"] for j in chosen[:n]]
    if rng.random() < absent:
        return {"prompt": prompt_for(ps, row["question"]), "response": NOT_FOUND, "type": "absent"}
    ps.append(row["passage"])
    rng.shuffle(ps)
    pos = ps.index(row["passage"]) + 1
    return {
        "prompt": prompt_for(ps, row["question"]),
        "response": f"ANSWER: {row['answer']} | SOURCE: [{pos}]",
        "type": "present",
    }


def _rows_tydi(lang, window_chars, clean):
    from .tydi_sft import load, window

    va = load("validation", lang)
    banned_t, banned_c = {r["title"] for r in va}, {r["context"] for r in va}
    out = []
    for r in load("train", lang):
        if r["title"] in banned_t or r["context"] in banned_c:
            continue
        a, st = r["answers"]["text"][0], int(r["answers"]["answer_start"][0])
        w = window(r["context"], st, len(a), window_chars)
        if a in w:
            out.append(
                {
                    "passage": clean(w),
                    "question": r["question"].strip(),
                    "answer": a,
                    "title": r["title"],
                }
            )
    return out


def _rows_squad(window_chars, clean):
    from .squad_ar import load_clean
    from .tydi_sft import window

    out = []
    for r in load_clean()[0]:
        w = window(r["context"], r["start"], len(r["answer"]), window_chars)
        if r["answer"] in w:
            out.append(
                {
                    "passage": clean(w),
                    "question": r["question"],
                    "answer": r["answer"],
                    "title": r["context"][:80],
                }
            )
    return out


def _build(rows, n, absent, rng, prompt_for, norm):
    from sklearn.feature_extraction.text import TfidfVectorizer

    rng.shuffle(rows)
    examples_rows = rows[:n]
    pool = rows[: max(n, min(len(rows), 5000))]
    vec = TfidfVectorizer(
        preprocessor=norm, token_pattern=r"(?u)\b\w\w+\b", sublinear_tf=True, min_df=2, max_df=0.3
    )
    m = vec.fit_transform([p["passage"] for p in pool])
    q = vec.transform([r["question"] for r in examples_rows])
    out = []
    for i, r in enumerate(examples_rows):
        sc = (q[i] @ m.T).toarray()[0]
        near = [
            int(j)
            for j in sc.argsort()[::-1][:40]
            if sc[j] > 0.02 and pool[j]["passage"] != r["passage"]
        ]
        ex = make_example(rng, r, i, pool, near, absent=absent, prompt_for=prompt_for)
        if ex:
            out.append(ex)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="fish data cite-sft")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-tydi-ar", type=int, default=3500)
    ap.add_argument("--n-squad-ar", type=int, default=3500)
    ap.add_argument("--n-tydi-en", type=int, default=3000)
    ap.add_argument("--absent", type=float, default=0.15)
    ap.add_argument("--window", type=int, default=900)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    from ..evals.cite import clean_passage, norm, prompt_for

    rng = random.Random(a.seed)
    parts = [
        ("tydi-ar", _rows_tydi("arabic", a.window, clean_passage), a.n_tydi_ar),
        ("squad-ar", _rows_squad(a.window, clean_passage), a.n_squad_ar),
        ("tydi-en", _rows_tydi("english", a.window, clean_passage), a.n_tydi_en),
    ]
    allx = []
    for name, rows, n in parts:
        ex = _build(rows, n, a.absent, rng, prompt_for, norm)
        print(
            f"{name}: {len(rows)} rows -> {len(ex)} examples ({sum(e['type'] == 'absent' for e in ex)} absent)"
        )
        allx += ex
    rng.shuffle(allx)
    with open(f"{a.out}.jsonl", "w", encoding="utf-8") as f:
        for e in allx:
            f.write(
                json.dumps({"prompt": e["prompt"], "response": e["response"]}, ensure_ascii=False)
                + "\n"
            )
    print(f"wrote {len(allx)} examples to {a.out}.jsonl")
