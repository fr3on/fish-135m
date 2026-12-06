"""Citation test without a judge model. A model gets numbered passages and a question and must answer in the format
    ANSWER: <short answer> | SOURCE: [n]        or        ANSWER: NOT FOUND | SOURCE: none
Test questions are the TyDi QA GoldP pilot set (rebuilt by scripts/rebuild_pilot_items.py): 200 Arabic + 200 English questions, two kinds of passage lists:
  easy: gold passage + 5 random passages (6)        hard: gold passage + 5 near-miss passages found by TF-IDF (6, from hard_sets.json)
  present = the gold passage is in the list; absent = it is removed (5 passages), so the right reply is NOT FOUND.
Scored by code: answer_contains (a gold answer span appears in the reply after normalisation), f1 (token overlap with the best gold span),
source_gold (the cited number is the gold passage), not_found (the model declined). The earlier results in results/cite_judged*.json used the 27B as judge, so they are not the same metric."""

import collections, json, re

FMT = (
    "Answer the question using ONLY the numbered passages below. Reply in exactly this format:\nANSWER: <short answer, in the same language as the question> | SOURCE: [n]\n"
    "where n is the number of the passage that contains the answer. If the passages do not contain the answer, reply exactly: ANSWER: NOT FOUND | SOURCE: none\n\nPassages:\n{ctx}\n\nQuestion: "
)
_TR = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


def norm(s: str) -> str:
    s = s.translate(_TR).lower()
    s = re.sub(r"[ً-ْـ]", "", s)
    s = re.sub(r"[أإآ]", "ا", s)
    s = s.replace("ى", "ي").replace("ة", "ه")
    return " ".join(re.sub(r"[^\w\s]", " ", s).split())


def f1(pred: str, gold: str) -> float:
    p, g = norm(pred).split(), norm(gold).split()
    if not p or not g:
        return 0.0
    c = sum((collections.Counter(p) & collections.Counter(g)).values())
    if c == 0:
        return 0.0
    pr, rc = c / len(p), c / len(g)
    return 2 * pr * rc / (pr + rc)


def clean_passage(p: str) -> str:
    """strip leading/trailing whitespace and Wikipedia reference markers like [1] or [1][2]: they collide with the passage numbers"""
    return re.sub(r"\s*(\[\d+\])+", "", p).strip()


def prompt_for(passages: list[str], question: str) -> str:
    return FMT.format(ctx="\n\n".join(f"[{k + 1}] {p}" for k, p in enumerate(passages))) + question


def parse(text: str) -> dict:
    m = re.search(r"ANSWER:\s*(.*?)\s*\|\s*SOURCE:\s*(.*)", text, re.S | re.I)
    if not m:
        return {
            "answer": text.strip(),
            "cited": [],
            "format_ok": False,
            "not_found": bool(re.search(r"NOT FOUND", text, re.I)),
        }
    ans, src = m.group(1).strip(), m.group(2)
    return {
        "answer": ans,
        "cited": [int(x) for x in re.findall(r"\d+", src)][:3],
        "format_ok": True,
        "not_found": "not found" in norm(ans),
    }


def cases(items: list[dict], hard: dict | None, kind: str, per_lang: int = 200) -> list[dict]:
    """test cases: id, lang, cond, passages, question, golds, gold_pos (1-based)"""
    out = []
    for lang in ("arabic", "english"):
        ids = [i for i, it in enumerate(items) if it["lang"] == lang][:per_lang]
        for i in ids:
            it = items[i]
            if kind == "hard":
                h = hard[str(i)]
                present, absent = h["present"], h["absent"]
                pos = present.index(it["passage"]) + 1
            else:
                present = it["mixed"]
                absent = [p for p in it["mixed"] if p != it["passage"]]
                pos = present.index(it["passage"]) + 1
            for cond, ps in (("present", present), ("absent", absent)):
                out.append(
                    {
                        "id": i,
                        "lang": lang,
                        "cond": cond,
                        "passages": ps,
                        "q": it["q"],
                        "golds": it["gold"],
                        "gold_pos": pos if cond == "present" else None,
                    }
                )
    return out


def score_one(case: dict, reply: str) -> dict:
    p = parse(reply)
    r = {
        "lang": case["lang"],
        "cond": case["cond"],
        "format_ok": p["format_ok"],
        "not_found": p["not_found"],
    }
    if case["cond"] == "present":
        a = norm(p["answer"])
        r["contains"] = float(
            any(norm(g) and norm(g) in a for g in case["golds"]) and not p["not_found"]
        )
        r["f1"] = 0.0 if p["not_found"] else max(f1(p["answer"], g) for g in case["golds"])
        r["source_gold"] = float(
            bool(p["cited"]) and p["cited"][0] == case["gold_pos"] and not p["not_found"]
        )
    return r


def summarize(rows: list[dict]) -> dict:
    out = {}
    for lang in ("arabic", "english"):
        pr = [r for r in rows if r["lang"] == lang and r["cond"] == "present"]
        ab = [r for r in rows if r["lang"] == lang and r["cond"] == "absent"]
        m = lambda xs, k: round(sum(x[k] for x in xs) / max(1, len(xs)), 3)
        out[lang] = {
            "n_present": len(pr),
            "answer_contains": m(pr, "contains"),
            "f1": m(pr, "f1"),
            "source_gold": m(pr, "source_gold"),
            "wrongly_not_found": m(pr, "not_found"),
            "format_ok": m(pr + ab, "format_ok"),
            "n_absent": len(ab),
            "said_not_found": m(ab, "not_found"),
            "answered_anyway": round(1 - m(ab, "not_found"), 3),
        }
    return out


def generate(
    model,
    tokenizer,
    prompts: list[str],
    max_new: int = 40,
    batch: int = 8,
    device: str = "cuda",
    max_len: int = 2048,
    prefix: str = "",
    ban_text: str = "",
) -> list[str]:
    """greedy generation with our model: ids = [EOS] + encode(prompt + newline) (+ encode(prefix)), stop at EOS.
    prefix forces the start of the reply (returned as part of it); ban_text forbids the first token of that text anywhere in the reply (used to forbid NOT FOUND)."""
    import torch

    outs = []
    for b in range(0, len(prompts), batch):
        pre = tokenizer.encode(prefix, force_normalize=True) if prefix else []
        seqs = [
            ([tokenizer.eos_id] + tokenizer.encode(p + "\n", force_normalize=True) + pre)[
                -(max_len - max_new) :
            ]
            for p in prompts[b : b + batch]
        ]
        longest = max(map(len, seqs))
        pad = tokenizer.eos_id
        ids = torch.tensor([[pad] * (longest - len(s)) + s for s in seqs], device=device)
        mask = torch.tensor([[0] * (longest - len(s)) + [1] * len(s) for s in seqs], device=device)
        bad = [[tokenizer.encode(ban_text, force_normalize=True)[0]]] if ban_text else None
        with torch.no_grad():
            g = model.generate(
                input_ids=ids,
                attention_mask=mask,
                max_new_tokens=max_new,
                do_sample=False,
                eos_token_id=tokenizer.eos_id,
                pad_token_id=pad,
                bad_words_ids=bad,
            )
        outs += [
            prefix + tokenizer.decode([t for t in row[longest:].tolist() if t != pad]) for row in g
        ]
    return outs


def run(
    model,
    tokenizer,
    items: list[dict],
    hard: dict | None,
    out: str | None = None,
    per_lang: int = 200,
    device: str = "cuda",
    clean: bool = False,
    batch: int = 8,
    max_new: int = 40,
) -> dict:
    result = {}
    for kind in ("easy", "hard") if hard else ("easy",):
        cs = cases(items, hard, kind, per_lang)
        replies = generate(
            model,
            tokenizer,
            [
                prompt_for(
                    [clean_passage(x) for x in c["passages"]] if clean else c["passages"], c["q"]
                )
                for c in cs
            ],
            device=device,
            batch=batch,
            max_new=max_new,
        )
        rows = [score_one(c, r) for c, r in zip(cs, replies)]
        result[kind] = {
            "summary": summarize(rows),
            "samples": [
                {"id": c["id"], "cond": c["cond"], "reply": r}
                for c, r in list(zip(cs, replies))[:12]
            ],
        }
        print(kind, json.dumps(result[kind]["summary"], ensure_ascii=False), flush=True)
    if out:
        json.dump(result, open(out, "w"), indent=1, ensure_ascii=False)
    return result
