"""Dump model replies with question, gold answer and gold passage for manual review.

usage (inside the work folder):
    python dump_answers.py <model.pt> <config> <tokenizer_dir> <xquad_items.json> <out.json> [n_per_lang]
"""

import json
import sys

import torch

from fish import config as C
from fish.evals import cite
from fish.plugins import load_builtin
from fish.registry import MODELS
from fish.tokenization import Tokenizer

model_path, config_path, tokenizer_dir, items_path, out_path = sys.argv[1:6]
n_per_lang = int(sys.argv[6]) if len(sys.argv) > 6 else 40

load_builtin()
cfg = C.load(config_path)
model = MODELS.get(cfg.model.name)(cfg.model, 2048)
model.load_state_dict(torch.load(model_path, map_location="cpu"))
model = model.bfloat16().cuda().eval()
tokenizer = Tokenizer(tokenizer_dir)

items = json.load(open(items_path))["items"]
rows = []
for lang in ("arabic", "english"):
    cases = [c for c in cite.cases(items, None, "easy", n_per_lang) if c["lang"] == lang]
    prompts = [cite.prompt_for(c["passages"], c["q"]) for c in cases]
    replies = cite.generate(model, tokenizer, prompts, batch=8)
    for case, reply in zip(cases, replies):
        score = cite.score_one(case, reply)
        passage = items[case["id"]]["passage"]
        rows.append(
            {
                "lang": lang,
                "cond": case["cond"],
                "q": case["q"],
                "gold": case["golds"],
                "gold_pos": case["gold_pos"],
                "reply": reply,
                "correct": score.get("contains"),
                "passage": passage[:500],
            }
        )

json.dump(rows, open(out_path, "w"), ensure_ascii=False, indent=1)
print(len(rows), "rows")
