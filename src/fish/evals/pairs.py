"""Score a model on held-out examples of the training data itself (prompt/target pairs the model never saw in training).
Comparing this with the TyDi citation test separates 'cannot read at all' from 'does not transfer to other kinds of questions'."""

import json
from . import cite


def run(
    model, tokenizer, path: str, device: str = "cuda", out: str | None = None, limit: int = 0
) -> dict:
    rows = [json.loads(l) for l in open(path)]
    rows = rows[:limit] if limit else rows
    replies = cite.generate(model, tokenizer, [r["prompt"] for r in rows], device=device)
    stat = {}
    for lang in ("ar", "en"):
        pr = [
            (r, p)
            for r, p in zip(rows, replies)
            if r["lang"] == lang and "NOT FOUND" not in r["target"]
        ]
        ab = [
            (r, p)
            for r, p in zip(rows, replies)
            if r["lang"] == lang and "NOT FOUND" in r["target"]
        ]

        def ok(r, p):
            t, q = cite.parse(r["target"]), cite.parse(p)
            return (
                cite.norm(t["answer"]) in cite.norm(q["answer"]) and not q["not_found"],
                bool(q["cited"]) and q["cited"][0] == t["cited"][0] and not q["not_found"],
                q["not_found"],
            )

        res = [ok(r, p) for r, p in pr]
        n = max(1, len(res))
        stat[lang] = {
            "n_present": len(pr),
            "answer_contains": round(sum(x[0] for x in res) / n, 3),
            "source_ok": round(sum(x[1] for x in res) / n, 3),
            "wrongly_not_found": round(sum(x[2] for x in res) / n, 3),
            "n_absent": len(ab),
            "said_not_found": round(
                sum(cite.parse(p)["not_found"] for _, p in ab) / max(1, len(ab)), 3
            ),
        }
    print("heldout", json.dumps(stat), flush=True)
    if out:
        json.dump(
            {
                "summary": stat,
                "samples": [
                    {"target": r["target"], "reply": p} for r, p in list(zip(rows, replies))[:10]
                ],
            },
            open(out, "w"),
            indent=1,
            ensure_ascii=False,
        )
    return stat
