"""General instruction data for `fish sft`: Arabic and English single-turn pairs, plain text (no chat template).

Sources: FreedomIntelligence/alpaca-gpt4-arabic (Arabic, apache-2.0) and yahma/alpaca-cleaned (English, cc-by-nc-4.0).
Both have GPT-4-style answers, so credit them if you release weights. Filters keep pairs a 137M model can learn: answer 20..--max-chars
characters, Arabic answers mostly Arabic, English answers mostly ASCII, no assistant boilerplate, no repeated prompts, and no
prompt/answer longer than the window. An English row with an input field becomes "<instruction>\n\n<input>".
Writes <out>.jsonl with prompt/response rows.

usage: fish data instruct --out data/instruct [--n-ar 28000 --n-en 20000 --max-chars 700]
"""

import argparse, json, random, re

BOILER = re.compile(
    r"(كذكاء اصطناعي|كنموذج لغوي|كنموذج ذكاء اصطناعي|لا يمكنني|لا استطيع|لا أستطيع|as an ai|language model|i cannot|i can't|i'm sorry|i am sorry|i don't have|i do not have)",
    re.I,
)


def arabic_fraction(t):
    letters = [c for c in t if c.isalpha()]
    return sum(1 for c in letters if "؀" <= c <= "ۿ") / max(1, len(letters))


def ascii_fraction(t):
    letters = [c for c in t if c.isalpha()]
    return sum(1 for c in letters if c.isascii()) / max(1, len(letters))


def keep(prompt, resp, lang, max_chars, seen):
    if (
        not prompt
        or not (20 <= len(resp) <= max_chars)
        or len(prompt) > 600
        or prompt in seen
        or BOILER.search(resp)
    ):
        return False
    ok = (
        arabic_fraction(resp) >= 0.7 and arabic_fraction(prompt) >= 0.5
        if lang == "ar"
        else ascii_fraction(resp) >= 0.95 and ascii_fraction(prompt) >= 0.95
    )
    if ok:
        seen.add(prompt)
    return ok


def load_ar():
    from huggingface_hub import hf_hub_download

    raw = json.load(
        open(
            hf_hub_download(
                "FreedomIntelligence/alpaca-gpt4-arabic",
                "alpaca-gpt4-arabic.json",
                repo_type="dataset",
            ),
            encoding="utf-8",
        )
    )
    for r in raw:
        c = r["conversations"]
        if len(c) == 2 and c[0]["from"] == "human" and c[1]["from"] == "gpt":
            yield c[0]["value"].strip(), c[1]["value"].strip()


def load_en():
    from huggingface_hub import hf_hub_download

    for r in json.load(
        open(
            hf_hub_download(
                "yahma/alpaca-cleaned", "alpaca_data_cleaned.json", repo_type="dataset"
            ),
            encoding="utf-8",
        )
    ):
        p = r["instruction"].strip() + (("\n\n" + r["input"].strip()) if r["input"].strip() else "")
        yield p, r["output"].strip()


def main(argv=None):
    ap = argparse.ArgumentParser(prog="fish data instruct")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-ar", type=int, default=28000)
    ap.add_argument("--n-en", type=int, default=20000)
    ap.add_argument("--max-chars", type=int, default=700)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    rng = random.Random(a.seed)
    rows = []
    for lang, src, n in (("ar", load_ar(), a.n_ar), ("en", load_en(), a.n_en)):
        seen, got = set(), []
        for p, r in src:
            if keep(p, r, lang, a.max_chars, seen):
                got.append({"prompt": p, "response": r})
        rng.shuffle(got)
        print(f"{lang}: kept {len(got)}, using {min(n, len(got))}")
        rows += got[:n]
    rng.shuffle(rows)
    with open(f"{a.out}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} rows to {a.out}.jsonl")
