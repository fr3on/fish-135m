"""Build citation fine-tune data from TyDi QA GoldP TRAIN (human-written questions) and an
independent test set from XQuAD.

usage (inside the work folder):
    fish data tydi-cite <qa_dir> <out_train.jsonl> <out_xquad_items.json>
    qa_dir has train/, dev/, xquad.ar/, xquad.en/

Rules, so that the TyDi dev score and the XQuAD score stay honest:
  1. a train row is dropped if its passage text or its document title also occurs in TyDi DEV
     (156 Arabic titles and 124 Arabic passages overlap otherwise),
  2. a train row is dropped if its passage shares an 8-word run with any XQuAD context,
  3. a distractor is dropped if it contains any gold answer string.
The prompt format is exactly the one the test uses (fish.evals.cite.prompt_for) and passages are
raw text cut at 1,200 characters, like the dev items.
Examples: 5 distractors (half random from other documents, half TF-IDF near-miss to the question)
+ gold; ABSENT share 15%: gold removed, 5 distractors, target NOT FOUND.
"""

import ast
import json
import os
import random
import re
import sys

CUT = 1200
ABSENT = 0.15
CAP = {"arabic": int(os.environ.get("AR_CAP", 4000)), "english": 10**9}
XQ_PER_LANG = 200


def ld(p):
    return [json.loads(x) for x in open(p)]


def grams(t, n=8):
    w = re.findall(r"\w+", t.lower())
    return {" ".join(w[i : i + n]) for i in range(max(0, len(w) - n + 1))}


def main(argv=None) -> None:
    import numpy as np
    import pandas as pd
    from sklearn.feature_extraction.text import TfidfVectorizer
    from ..evals.cite import norm, prompt_for

    argv = list(argv if argv is not None else sys.argv[1:])
    if len(argv) < 3 or argv[0] in ("-h", "--help"):
        raise SystemExit(__doc__)
    QA, OUT, XOUT = argv[:3]
    random.seed(11)

    # XQuAD contexts: any TyDi train passage sharing an 8-word run with one of them is dropped
    xq = {
        l: pd.read_parquet(f"{QA}/xquad.{x}/validation-00000-of-00001.parquet")
        for l, x in (("arabic", "ar"), ("english", "en"))
    }
    xgrams = set()
    for df in xq.values():
        for c in df.context.unique():
            xgrams |= grams(c)

    report = {}
    rows_out = []
    for lang in ("arabic", "english"):
        tr = ld(f"{QA}/train/{lang}-train.jsonl")
        dv = ld(f"{QA}/dev/{lang}-dev.jsonl")
        dvp = {r["passage_text"].strip() for r in dv}
        dvt = {r["document_title"] for r in dv}
        keep = []
        drop = {"dev_passage": 0, "dev_title": 0, "xquad_overlap": 0, "no_answer": 0}

        for r in tr:
            ans = (
                r["answers"]
                if not isinstance(r["answers"], str)
                else ast.literal_eval(r["answers"])
            )
            gold = [a["text"] for a in ans if a["text"].strip()]
            if not gold:
                drop["no_answer"] += 1
                continue
            if r["passage_text"].strip() in dvp:
                drop["dev_passage"] += 1
                continue
            if r["document_title"] in dvt:
                drop["dev_title"] += 1
                continue
            if grams(r["passage_text"]) & xgrams:
                drop["xquad_overlap"] += 1
                continue
            keep.append(
                {
                    "q": r["question_text"].strip(),
                    "gold": gold,
                    "passage": r["passage_text"][:CUT],
                    "title": r["document_title"],
                }
            )

        random.shuffle(keep)
        keep = keep[: CAP[lang]]
        docs = [k["passage"] for k in keep]

        # TF-IDF over the kept passages, to find near-miss distractors for each question
        vec = TfidfVectorizer(
            preprocessor=norm,
            token_pattern=r"(?u)\b\w\w+\b",
            sublinear_tf=True,
            min_df=2,
            max_df=0.3,
        )
        M = vec.fit_transform(docs)
        Q = vec.transform([k["q"] for k in keep])
        n_abs = n_pres = 0
        skipped = 0

        for i, k in enumerate(keep):
            sc = (Q[i] @ M.T).toarray()[0]
            sc[i] = -1
            for j, o in enumerate(keep):
                if o["title"] == k["title"]:
                    sc[j] = -1
            near = [int(x) for x in np.argsort(-sc)[:40] if sc[x] > 0.02]
            absent = random.random() < ABSENT
            nd = 5
            ok_near = [j for j in near if not any(g.lower() in docs[j].lower() for g in k["gold"])]
            rnd_pool = [
                j
                for j in random.sample(range(len(keep)), 60)
                if keep[j]["title"] != k["title"]
                and not any(g.lower() in docs[j].lower() for g in k["gold"])
            ]
            pick = ok_near[:25]
            a = random.sample(pick, min(len(pick), 3)) if len(pick) >= 3 else []
            d = a + [j for j in rnd_pool if j not in a][: nd - len(a)]
            if len(d) < nd:
                skipped += 1
                continue

            if absent:
                ps = [docs[j] for j in d]
                target = "ANSWER: NOT FOUND | SOURCE: none"
                n_abs += 1
            else:
                ps = [docs[j] for j in d[:nd]] + [k["passage"]]
                random.shuffle(ps)
                pos = ps.index(k["passage"]) + 1
                target = f"ANSWER: {k['gold'][0]} | SOURCE: [{pos}]"
                n_pres += 1
            rows_out.append(
                {
                    "lang": lang[:2],
                    "type": "absent" if absent else "present",
                    "prompt": prompt_for(ps, k["q"]),
                    "target": target,
                }
            )

        report[lang] = {
            "train_rows": len(tr),
            "dropped": drop,
            "kept": len(keep),
            "present": n_pres,
            "absent": n_abs,
            "skipped_few_distractors": skipped,
        }

    random.shuffle(rows_out)
    with open(OUT, "w") as f:
        for r in rows_out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # independent test: XQuAD, same item layout as the TyDi pilot items (mixed = gold + 5 random passages of other contexts)
    items = []
    for lang, df in xq.items():
        ctx = list(df.context.unique())
        rows = [r for _, r in df.iterrows()]
        random.shuffle(rows)
        got = 0
        for r in rows:
            txt = list(r["answers"]["text"])
            st = list(r["answers"]["answer_start"])
            c = r["context"]
            if not txt or any(s + len(t) > CUT for s, t in zip(st[:1], txt[:1])):
                continue
            others = [x[:CUT] for x in ctx if x != c]
            ps = random.sample(others, 5) + [c[:CUT]]
            random.shuffle(ps)
            items.append(
                {"lang": lang, "q": r["question"], "gold": txt, "passage": c[:CUT], "mixed": ps}
            )
            got += 1
            if got == XQ_PER_LANG:
                break
        report["xquad_" + lang] = got

    json.dump({"items": items}, open(XOUT, "w"), ensure_ascii=False)
    print(json.dumps(report, indent=1))
    print("train examples", len(rows_out))
