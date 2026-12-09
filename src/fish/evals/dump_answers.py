"""Dump model replies with question, gold answer and gold passage for manual review.

usage:
    fish dump-answers <model.pt> <config> <tokenizer_dir> <xquad_items.json> <out.json> [n_per_lang]
"""

import json


def main(argv=None) -> None:
    import torch
    from .. import config as C
    from ..plugins import load_builtin
    from ..registry import MODELS
    from ..tokenization import Tokenizer
    from . import cite

    argv = list(argv if argv is not None else [])
    model_path, config_path, tokenizer_dir, items_path, out_path = argv[:5]
    n_per_lang = int(argv[5]) if len(argv) > 5 else 40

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
