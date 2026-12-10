"""A small fixed check of instruction following for a base-size model: 42 short prompts (Arabic and English), scored by rules, no judge.

  fact    12 Arabic + 12 English questions with one obvious answer: pass when the reply contains an accepted answer
  format  4 + 4 prompts with a checkable format (a list, yes/no, one word, a translation)
  open    5 + 5 free prompts, only the general checks below

General checks on every reply: answers in the language of the prompt (fact and open prompts), is not a loop (at least half of the
words in a reply of 10+ words are distinct), and stops by itself (end token before --max-new). `pass` is the share of fact and
format prompts answered correctly. Replies are saved so they can be read.  Greedy decoding with repetition_penalty 1.15.
"""

import json, re

AR_FACT = [
    ("ما هي عاصمة مصر؟", ["القاهرة"]),
    ("ما هي عاصمة فرنسا؟", ["باريس"]),
    ("ما هي عاصمة اليابان؟", ["طوكيو"]),
    ("كم عدد أيام الأسبوع؟", ["7", "سبعة", "سبع"]),
    ("ما هو أكبر كوكب في المجموعة الشمسية؟", ["المشتري"]),
    ("ما هو لون السماء في النهار الصافي؟", ["ازرق", "الازرق"]),
    ("ما هو ناتج 5 + 3؟", ["8", "ثمانية", "ثمان"]),
    ("ما هي عاصمة السعودية؟", ["الرياض"]),
    ("ما هي اللغة الرسمية في مصر؟", ["العربية"]),
    ("ما هو أطول نهر في أفريقيا؟", ["النيل"]),
    ("كم عدد أشهر السنة؟", ["12", "اثنا عشر", "اثني عشر"]),
    ("ما هو الحيوان المعروف بملك الغابة؟", ["الاسد"]),
]
EN_FACT = [
    ("What is the capital of Italy?", ["rome"]),
    ("What is the capital of Germany?", ["berlin"]),
    ("How many days are in a week?", ["7", "seven"]),
    ("What is 6 + 7?", ["13", "thirteen"]),
    ("Which planet is known as the Red Planet?", ["mars"]),
    ("What is the chemical formula of water?", ["h2o"]),
    ("Who wrote Romeo and Juliet?", ["shakespeare"]),
    ("What is the largest ocean on Earth?", ["pacific"]),
    ("How many months are in a year?", ["12", "twelve"]),
    ("What colour do you get by mixing blue and yellow?", ["green"]),
    ("What is the opposite of hot?", ["cold"]),
    ("What is the capital of Spain?", ["madrid"]),
]


def _lines3(r):
    return len([x for x in r.splitlines() if x.strip()]) >= 3 or len(re.findall(r"[,،]", r)) >= 2


def _words(r):
    return len(r.split())


FORMAT = [
    ("اكتب ثلاث فواكه، كل واحدة في سطر.", _lines3),
    ("أجب بنعم أو لا: هل الشمس نجم؟", lambda r: "نعم" in r),
    ("اكتب كلمة واحدة فقط: ما عكس كلمة كبير؟", lambda r: _words(r) <= 2 and "صغير" in r),
    ("ترجم إلى الإنجليزية: كتاب", lambda r: "book" in r.lower()),
    ("List three fruits, one per line.", _lines3),
    ("Answer yes or no: Is the sun a star?", lambda r: "yes" in r.lower()),
    (
        "Reply with one word: what is the opposite of big?",
        lambda r: _words(r) <= 2 and "small" in r.lower(),
    ),
    ("Translate to Arabic: book", lambda r: "كتاب" in r),
]
AR_OPEN = [
    "اكتب جملة عن فصل الشتاء.",
    "اشرح بإيجاز ما هي الفاكهة.",
    "اكتب نصيحة قصيرة للطلاب.",
    "صف مدينة القاهرة في جملتين.",
    "اكتب تحية صباحية قصيرة.",
]
EN_OPEN = [
    "Write one sentence about winter.",
    "Briefly explain what a fruit is.",
    "Give a short tip for students.",
    "Describe Cairo in two sentences.",
    "Write a short good-morning greeting.",
]


def squash(t):
    """lower case, no diacritics, alef/ya/ta-marbuta variants merged: for matching accepted answers"""
    t = re.sub(r"[ً-ْـ]", "", t.lower())
    return t.translate({ord("أ"): "ا", ord("إ"): "ا", ord("آ"): "ا", ord("ى"): "ي", ord("ة"): "ه"})


def arabic_fraction(t):
    letters = [c for c in t if c.isalpha()]
    return sum("؀" <= c <= "ۿ" for c in letters) / max(1, len(letters))


def cases():
    out = [{"kind": "fact", "lang": "ar", "prompt": p, "ok": a} for p, a in AR_FACT]
    out += [{"kind": "fact", "lang": "en", "prompt": p, "ok": a} for p, a in EN_FACT]
    out += [
        {"kind": "format", "lang": "ar" if i < 4 else "en", "prompt": p, "check": c}
        for i, (p, c) in enumerate(FORMAT)
    ]
    out += [{"kind": "open", "lang": "ar", "prompt": p} for p in AR_OPEN] + [
        {"kind": "open", "lang": "en", "prompt": p} for p in EN_OPEN
    ]
    return out


def score(case, reply, finished):
    """returns the check results of one reply"""
    ws = reply.split()
    r = {"finished": finished, "no_loop": len(ws) < 10 or len(set(ws)) / len(ws) >= 0.5}
    if case["kind"] == "fact":
        r["correct"] = any(squash(a) in squash(reply) for a in case["ok"])
    elif case["kind"] == "format":
        r["correct"] = bool(case["check"](reply))
    if case["kind"] != "format":
        r["lang_ok"] = (
            arabic_fraction(reply) >= 0.5 if case["lang"] == "ar" else arabic_fraction(reply) <= 0.1
        )
    return r


def run(models, out="", max_new=80, device="cuda"):
    import torch
    from .. import hf

    cs, result = cases(), {}
    for m in models:
        lm = hf.load(m, torch.float32, device)
        net, replies = lm.model.eval(), []
        for c in cs:
            ids = torch.tensor([[lm.eos] + lm.encode(c["prompt"] + "\n")], device=device)
            with torch.no_grad():
                o = net.generate(
                    ids,
                    attention_mask=torch.ones_like(ids),
                    pad_token_id=lm.eos,
                    eos_token_id=lm.eos,
                    do_sample=False,
                    max_new_tokens=max_new,
                    repetition_penalty=1.15,
                )
            gen = o[0, ids.shape[1] :].tolist()
            replies.append((lm.decode(gen).strip(), lm.eos in gen))
        rows = [score(c, r, f) for c, (r, f) in zip(cs, replies)]

        def mean(key, pick):
            v = [r[key] for r, c in zip(rows, cs) if key in r and pick(c)]
            return round(100 * sum(v) / max(1, len(v)), 1)

        res = {
            "fact_ar": mean("correct", lambda c: c["kind"] == "fact" and c["lang"] == "ar"),
            "fact_en": mean("correct", lambda c: c["kind"] == "fact" and c["lang"] == "en"),
            "format": mean("correct", lambda c: c["kind"] == "format"),
            "pass": mean("correct", lambda c: c["kind"] != "open"),
            "lang_ok": mean("lang_ok", lambda c: True),
            "no_loop": mean("no_loop", lambda c: True),
            "finished": mean("finished", lambda c: True),
        }
        print(m, json.dumps(res), flush=True)
        result[m] = {
            "summary": res,
            "replies": [{"prompt": c["prompt"], "reply": r} for c, (r, _) in zip(cs, replies)],
        }
        del lm, net
        torch.cuda.empty_cache()
    if out:
        with open(out, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=1)
    return result
