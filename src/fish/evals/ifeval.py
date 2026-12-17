"""IFEval (Zhou et al., 2023) with the official checker: 541 English prompts with verifiable instructions.

The checker is Google's `instruction_following_eval` code (Apache-2.0). It is not copied into this repo: download the folder
from https://github.com/google-research/google-research/tree/master/instruction_following_eval and its
`data/input_data.jsonl`, install its requirements (absl-py, nltk, langdetect, immutabledict), and pass the folder that contains
`instruction_following_eval/` as --scorer-dir. The English prompts only; the Arabic version of IFEval is gated and not used.

Reports strict and loose accuracy at prompt level (all instructions of a prompt followed) and at instruction level, with a 95%
bootstrap interval for the prompt level, the share of replies that finish before --max-new, and the paired difference of the
strict prompt level to the first model. With --by-instruction it also lists the strict instruction-level accuracy for every
instruction type, so a gain can be checked against types a fine-tune never saw.
Each model is run with the template saved next to it (sft_config.json), its own chat template (hub instruct models) or "{prompt}\n".
Greedy decoding, 256 new tokens, repetition_penalty 1.05.
"""

import json, sys
from collections import defaultdict

from .ifsuite import boot_ci, generate, paired_ci


def load_scorer(scorer_dir):
    sys.path.insert(0, scorer_dir)
    from instruction_following_eval import evaluation_lib

    return evaluation_lib


def by_instruction(inputs, outs):
    """strict instruction-level counts per instruction id: {id: [followed, total]}"""
    per = defaultdict(lambda: [0, 0])
    for x, o in zip(inputs, outs):
        for iid, ok in zip(x.instruction_id_list, o.follow_instruction_list):
            per[iid][0] += int(ok)
            per[iid][1] += 1
    return dict(per)


def run(
    models, prompts, scorer_dir, out="", max_new=256, bs=16, rep_pen=1.05, limit=0, per_type=False
):
    E = load_scorer(scorer_dir)
    inputs = E.read_prompt_list(prompts)
    if limit:
        inputs = inputs[:limit]
    cases = [
        {"id": i, "lang": "en", "cat": "ifeval", "prompt": x.prompt} for i, x in enumerate(inputs)
    ]
    res, rows, strict_prompt = {}, {}, {}
    for m in models:
        gen = generate(m, cases, max_new, bs, None, rep_pen)
        replies = {c["prompt"]: g[0] for c, g in zip(cases, gen)}
        rows[m] = [{"reply": g[0], "finished": g[1]} for g in gen]
        summ = {}
        for mode, fn in (
            ("strict", E.test_instruction_following_strict),
            ("loose", E.test_instruction_following_loose),
        ):
            outs = [fn(x, replies) for x in inputs]
            prompt_ok = [int(o.follow_all_instructions) for o in outs]
            inst_ok = [int(v) for o in outs for v in o.follow_instruction_list]
            summ[mode] = {"prompt": boot_ci(prompt_ok), "inst": 100 * sum(inst_ok) / len(inst_ok)}
            if mode == "strict":
                strict_prompt[m] = prompt_ok
                if per_type:
                    summ["by_instruction"] = by_instruction(inputs, outs)
        res[m] = summ
        print(f"\n{m}")
        for mode in ("strict", "loose"):
            mean, lo, hi = summ[mode]["prompt"]
            print(
                f"  {mode:6s} prompt-level {mean:5.1f} [{lo:5.1f}, {hi:5.1f}]"
                f"   instruction-level {summ[mode]['inst']:5.1f}"
            )
        fin = 100 * sum(r["finished"] for r in rows[m]) / len(rows[m])
        print(f"  finished within {max_new} tokens: {fin:.0f}%")
        if per_type:
            for iid, (k, n) in sorted(summ["by_instruction"].items()):
                print(f"    {iid:48s} {k:3d} of {n:3d}")
    first = models[0]
    for m in models[1:]:
        d, lo, hi = paired_ci(strict_prompt[m], strict_prompt[first])
        print(f"paired strict prompt-level {m} minus {first}: {d:+.1f} [{lo:+.1f}, {hi:+.1f}]")
    if out:
        with open(out, "w", encoding="utf-8") as f:
            json.dump({"res": res, "rows": rows}, f, ensure_ascii=False)
    return res
