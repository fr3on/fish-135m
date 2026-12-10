"""Extractive question answering: exact match and token F1 of the model's reply against the gold answers, with 95% bootstrap
intervals over the questions and over the paired difference to the first model.

Items: .jsonl, each {"prompt": ..., "answers": [...], "id": ...}; the prompt is what the model was fine-tuned on (see
`fish data tydi-sft`). The model reads  [eos] + tokens(normalise(shots + prompt + newline))  and answers greedily in float32;
the reply is cut at the first line break. Every model is scored with the same Arabic normaliser and without punctuation, so
the answers are compared alike whatever tokenizer the model has. --shots N puts N short solved examples from a training file
in front of the question."""

import collections, json, string

PUNCT = set(string.punctuation) | set("،؛؟«»")


def norm_tokens(s: str, normalize) -> list[str]:
    s = normalize(s).lower()
    return "".join(c for c in s if c not in PUNCT).split()


def f1(pred: list[str], gold: list[str]) -> float:
    n = sum((collections.Counter(pred) & collections.Counter(gold)).values())
    if n == 0:
        return 0.0
    p, r = n / len(pred), n / len(gold)
    return 2 * p * r / (p + r)


def score_one(pred: str, answers: list[str], normalize) -> tuple[float, float]:
    """(exact match, F1) of one reply against its gold answers, the best over the answers"""
    pt = norm_tokens(pred, normalize)
    gs = [norm_tokens(g, normalize) for g in answers]
    return max(float(pt == g) for g in gs), (max(f1(pt, g) for g in gs) if pt else 0.0)


def shots_prefix(train_path: str, n: int, max_chars: int = 450) -> str:
    with open(train_path, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    short = [r for r in rows if len(r["prompt"]) < max_chars][:n]
    return "".join(r["prompt"] + "\n" + r["response"] + "\n\n" for r in short)


def run(
    models, items_path, limit=0, max_new=24, shots=0, train="", draws=10000, out="", device="cuda"
) -> dict:
    import numpy as np
    import torch
    from .. import hf
    from ..registry import NORMALIZERS
    from .. import tokenization  # noqa: F401  (registers the normalisers)

    score_norm = NORMALIZERS.get("arabic")
    with open(items_path, encoding="utf-8") as f:
        items = [json.loads(l) for l in f if l.strip()]
    if limit:
        items = items[:limit]
    prefix = shots_prefix(train, shots) if shots else ""
    if shots:
        print(f"{shots}-shot prefix, {len(prefix)} characters")
    per_item, summary = {}, {}
    for m in models:
        lm = hf.load(m, torch.float32, device)
        net, ems, f1s, preds = lm.model.eval(), [], [], []
        for it in items:
            ids = torch.tensor([[lm.eos] + lm.encode(prefix + it["prompt"] + "\n")], device=device)
            with torch.no_grad():
                o = net.generate(
                    ids,
                    attention_mask=torch.ones_like(ids),
                    pad_token_id=lm.eos,
                    eos_token_id=lm.eos,
                    do_sample=False,
                    max_new_tokens=max_new,
                )
            pred = lm.decode(o[0, ids.shape[1] :]).split("\n")[0].strip()
            e, f = score_one(pred, it["answers"], score_norm)
            ems.append(e)
            preds.append(pred)
            f1s.append(f)
        per_item[m] = (np.array(ems), np.array(f1s), preds)
        n = len(items)
        summary[m] = {
            "EM": round(100 * float(np.mean(ems)), 1),
            "F1": round(100 * float(np.mean(f1s)), 1),
            "n": n,
        }
        print(f"{m}: EM {summary[m]['EM']}  F1 {summary[m]['F1']}  (n={n})", flush=True)
        del lm, net
        torch.cuda.empty_cache()
    idx = np.random.default_rng(0).integers(0, len(items), size=(draws, len(items)))
    names = list(per_item)
    print("\n95% bootstrap intervals (questions resampled):")
    for nm in names:
        for k, lab in ((0, "EM"), (1, "F1")):
            v = per_item[nm][k]
            lo, hi = np.percentile(v[idx].mean(1) * 100, [2.5, 97.5])
            summary[nm][lab + "_ci"] = [round(float(lo), 1), round(float(hi), 1)]
            print(f"  {nm:40s} {lab} {v.mean() * 100:5.1f}  [{lo:.1f}, {hi:.1f}]")
    for nm in names[1:]:
        for k, lab in ((0, "EM"), (1, "F1")):
            d = per_item[nm][k] - per_item[names[0]][k]
            lo, hi = np.percentile(d[idx].mean(1) * 100, [2.5, 97.5])
            print(f"  {nm} minus {names[0]}: {lab} {d.mean() * 100:+.1f}  [{lo:+.1f}, {hi:+.1f}]")
    if out:
        with open(out, "w") as f:
            json.dump(
                {
                    "summary": summary,
                    "per_item": {
                        k: {"em": v[0].tolist(), "f1": v[1].tolist(), "pred": v[2]}
                        for k, v in per_item.items()
                    },
                },
                f,
            )
    return summary
