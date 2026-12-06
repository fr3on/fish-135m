"""A tokenizer that carries its own text normaliser. Earlier in this project the Arabic normalisation (norm_ar) had to be remembered separately at inference;
here it is stored next to tokenizer.json (fish_tokenizer.json) and applied by encode(), so it cannot be forgotten."""

import json, os, re
from .registry import NORMALIZERS

_DIAC = re.compile("[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed\u0640]")
_AR = re.compile(r"[؀-ۿ]")


def arabic_fraction(t: str) -> float:
    letters = [c for c in t[:3000] if c.isalpha()]
    return sum(1 for c in letters if _AR.match(c)) / max(1, len(letters))


@NORMALIZERS.register("none")
def _none(t: str) -> str:
    return t


def normalize_arabic_always(t: str) -> str:
    """remove diacritics and tatweel, merge alef forms, alef maqsura -> yaa, whatever the language mix of the text"""
    return _DIAC.sub("", t).replace("أ", "ا").replace("إ", "ا").replace("آ", "ا").replace("ى", "ي")


@NORMALIZERS.register("arabic")
def _arabic(t: str) -> str:
    """as normalize_arabic_always, but only for text that is mostly Arabic (this is what pretraining used)"""
    return t if arabic_fraction(t) <= 0.5 else normalize_arabic_always(t)


class Tokenizer:
    def __init__(self, folder: str):
        from tokenizers import (
            Tokenizer as _T,
        )  # imported here so the core works without the training dependencies

        self.folder = folder
        self._tk = _T.from_file(os.path.join(folder, "tokenizer.json"))
        meta = json.load(open(os.path.join(folder, "fish_tokenizer.json")))
        self.normalize = NORMALIZERS.get(meta["normalizer"])
        self.eos_token = meta["eos_token"]
        self.eos_id = self._tk.token_to_id(self.eos_token)
        if self.eos_id is None:
            raise ValueError(f"eos token {self.eos_token!r} is not in the vocabulary")

    @property
    def vocab_size(self) -> int:
        return self._tk.get_vocab_size()

    def encode(self, text: str, force_normalize: bool = False) -> list[int]:
        return self._tk.encode(
            normalize_arabic_always(text) if force_normalize else self.normalize(text)
        ).ids

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        return [e.ids for e in self._tk.encode_batch([self.normalize(t) for t in texts])]

    def decode(self, ids: list[int]) -> str:
        return self._tk.decode(ids)


def write_meta(folder: str, normalizer: str, eos_token: str = "<|endoftext|>") -> None:
    NORMALIZERS.get(normalizer)
    json.dump(
        {"normalizer": normalizer, "eos_token": eos_token},
        open(os.path.join(folder, "fish_tokenizer.json"), "w"),
    )
