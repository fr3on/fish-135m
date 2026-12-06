"""Multiple-choice benchmark tasks. Each registered task is  fn(limit: int) -> list[Example]  and only does data loading and prompt formatting.
Dataset ids and columns were checked against the Hugging Face datasets server on 2026-12-04."""

import re
from dataclasses import dataclass
from ..registry import TASKS


@dataclass
class Example:
    context: str
    choices: list[str]
    gold: int


def _take(ds, limit: int):
    return ds.select(range(min(limit, len(ds)))) if limit else ds


def _clean(s: str) -> str:
    return re.sub(r"\[.*?\]", "", s).replace("  ", " ").strip()


@TASKS.register("hellaswag")
def hellaswag(limit: int = 0) -> list[Example]:
    from datasets import load_dataset

    ds = _take(load_dataset("Rowan/hellaswag", split="validation"), limit)
    return [
        Example(
            _clean(d["activity_label"] + ": " + d["ctx_a"] + " " + d["ctx_b"].capitalize()),
            [_clean(e) for e in d["endings"]],
            int(d["label"]),
        )
        for d in ds
    ]


@TASKS.register("arc_easy")
def arc_easy(limit: int = 0) -> list[Example]:
    from datasets import load_dataset

    ds = _take(load_dataset("allenai/ai2_arc", "ARC-Easy", split="test"), limit)
    return [
        Example(
            "Question: " + d["question"] + "\nAnswer:",
            d["choices"]["text"],
            d["choices"]["label"].index(d["answerKey"]),
        )
        for d in ds
        if d["answerKey"] in d["choices"]["label"]
    ]


@TASKS.register("arabicmmlu")
def arabicmmlu(limit: int = 0) -> list[Example]:
    from datasets import load_dataset

    out = []
    for d in _take(load_dataset("MBZUAI/ArabicMMLU", "All", split="test"), limit):
        options = [d[f"Option {i}"] for i in range(1, 6) if d.get(f"Option {i}")]
        gold = "ABCDE".find(d["Answer Key"] or "")
        if 0 <= gold < len(options):
            out.append(
                Example("سؤال: " + d["Question"] + "\nالإجابة:", [str(o) for o in options], gold)
            )
    return out


@TASKS.register("alghafa_exams")
def alghafa_exams(limit: int = 0) -> list[Example]:
    from datasets import load_dataset

    ds = _take(
        load_dataset("OALL/AlGhafa-Arabic-LLM-Benchmark-Native", "mcq_exams_test_ar", split="test"),
        limit,
    )
    return [
        Example(
            "سؤال: " + d["query"] + "\nالإجابة:",
            [d[f"sol{i}"] for i in range(1, 5) if d.get(f"sol{i}")],
            int(d["label"]),
        )
        for d in ds
    ]  # labels are 0-based (values 0-3 seen; row 3 has label 2 and sol3 is the right answer)
