"""Why does a model fail the citation test? Probes that need no new training, run on the easy test set.
 P1 gold_only   : only the gold passage in the prompt (no distractors). If the model still cannot answer, it cannot read at all.
 P2 nll_gain    : negative log-likelihood of the gold answer given the passage list that contains it, against the list without it.
                  If the passages are used, the gold answer is much more likely in the first case.
 P4 forced       : the reply is forced to start with "ANSWER: " and the first token of NOT FOUND is banned: can the model find the answer and the source when it may not refuse?
 P3 refuse_auc  : likelihood of 'ANSWER: NOT FOUND' with and without the gold passage. AUC = chance that the model finds NOT FOUND more likely
                  for a list without the answer than for one with it (0.5 = the decision does not depend on the content, 1.0 = perfect).
Run with the fine-tuned model; compare with the same probes on other checkpoints."""

import json
from . import cite


def _nll(
    model, tokenizer, prompt: str, continuation: str, device: str, max_len: int = 2048
) -> float:
    import torch

    ctx = [tokenizer.eos_id] + tokenizer.encode(prompt + "\n", force_normalize=True)
    cont = tokenizer.encode(continuation, force_normalize=True)
    ids = (ctx + cont)[-max_len:]
    k = len(cont)
    x = torch.tensor([ids], device=device)
    with torch.no_grad():
        logits = model(input_ids=x).logits[0].float()
    logp = torch.log_softmax(logits[-k - 1 : -1], -1)
    tgt = torch.tensor(ids[-k:], device=device)
    return -logp.gather(1, tgt[:, None]).sum().item()


def auc(pos: list[float], neg: list[float]) -> float:
    """probability that a random 'positive' score is higher than a random 'negative' one (ties count half)"""
    if not pos or not neg:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def run(
    model,
    tokenizer,
    items: list[dict],
    per_lang: int = 100,
    device: str = "cuda",
    out: str | None = None,
) -> dict:
    cs = cite.cases(items, None, "easy", per_lang)
    pres = {c["id"]: c for c in cs if c["cond"] == "present"}
    absn = {c["id"]: c for c in cs if c["cond"] == "absent"}
    result = {}
    for lang in ("arabic", "english"):
        ids = [i for i, c in pres.items() if c["lang"] == lang]
        # P1: gold passage only
        gold_cases = [dict(pres[i], passages=[items[i]["passage"]], gold_pos=1) for i in ids]
        replies = cite.generate(
            model,
            tokenizer,
            [cite.prompt_for(c["passages"], c["q"]) for c in gold_cases],
            device=device,
        )
        p1 = cite.summarize([cite.score_one(c, r) for c, r in zip(gold_cases, replies)])[lang]
        # P4: forced answer, full six-passage prompt and gold-only prompt
        full_cases = [pres[i] for i in ids]
        forced = cite.summarize(
            [
                cite.score_one(c, r)
                for c, r in zip(
                    full_cases,
                    cite.generate(
                        model,
                        tokenizer,
                        [cite.prompt_for(c["passages"], c["q"]) for c in full_cases],
                        device=device,
                        prefix="ANSWER:",
                        ban_text="NOT",
                    ),
                )
            ]
        )[lang]
        forced_gold = cite.summarize(
            [
                cite.score_one(c, r)
                for c, r in zip(
                    gold_cases,
                    cite.generate(
                        model,
                        tokenizer,
                        [cite.prompt_for(c["passages"], c["q"]) for c in gold_cases],
                        device=device,
                        prefix="ANSWER:",
                        ban_text="NOT",
                    ),
                )
            ]
        )[lang]
        # P2 / P3
        gain, nf_present, nf_absent, better = [], [], [], 0
        for i in ids:
            gold = pres[i]["golds"][0]
            pp = cite.prompt_for(pres[i]["passages"], pres[i]["q"])
            pa = cite.prompt_for(absn[i]["passages"], absn[i]["q"])
            a, b = (
                _nll(model, tokenizer, pp, "ANSWER: " + gold, device),
                _nll(model, tokenizer, pa, "ANSWER: " + gold, device),
            )
            gain.append(b - a)
            better += int(a < b)
            nf_present.append(
                _nll(model, tokenizer, pp, "ANSWER: NOT FOUND | SOURCE: none", device)
            )
            nf_absent.append(_nll(model, tokenizer, pa, "ANSWER: NOT FOUND | SOURCE: none", device))
        result[lang] = {
            "n": len(ids),
            "forced_6_passages": {
                "answer_contains": forced["answer_contains"],
                "f1": forced["f1"],
                "source_gold": forced["source_gold"],
            },
            "forced_gold_only": {
                "answer_contains": forced_gold["answer_contains"],
                "f1": forced_gold["f1"],
            },
            "gold_only": {
                "answer_contains": p1["answer_contains"],
                "wrongly_not_found": p1["wrongly_not_found"],
                "format_ok": p1["format_ok"],
            },
            "nll_gain_mean": round(sum(gain) / len(gain), 3),
            "gold_more_likely_with_passage": round(better / len(ids), 3),
            "notfound_nll_present": round(sum(nf_present) / len(ids), 3),
            "notfound_nll_absent": round(sum(nf_absent) / len(ids), 3),
            "refuse_auc": round(auc([-x for x in nf_absent], [-x for x in nf_present]), 3),
        }
        print(lang, json.dumps(result[lang], ensure_ascii=False), flush=True)
    if out:
        json.dump(result, open(out, "w"), indent=1, ensure_ascii=False)
    return result
