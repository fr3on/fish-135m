"""Load a causal language model and its tokenizer from a Hugging Face id or a folder, in one small object.
Fish exports (fish_normalize.py next to the weights) keep their own normaliser and use token 0 to start and end every text.
Any other model is treated as a reference model: raw text, its own tokenizer, its own end-of-text token."""

import importlib.util, os
from dataclasses import dataclass
from typing import Any, Callable


@dataclass
class Causal:
    path: str
    model: Any
    tokenizer: Any
    normalize: Callable[[str], str]
    eos: int
    is_fish: bool

    def encode(self, text: str) -> list[int]:
        return self.tokenizer(self.normalize(text), add_special_tokens=False)["input_ids"]

    def decode(self, ids) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=True)


def resolve(model: str) -> str:
    if os.path.isdir(model):
        return model
    from huggingface_hub import snapshot_download

    return snapshot_download(model)


def load_normalizer(path: str) -> Callable[[str], str]:
    spec = importlib.util.spec_from_file_location(
        "fish_normalize", os.path.join(path, "fish_normalize.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.normalize


def load(model: str, dtype=None, device: str = "cuda", train: bool = False) -> Causal:
    import torch
    from transformers import AutoModelForCausalLM

    path = resolve(model)
    is_fish = os.path.exists(os.path.join(path, "fish_normalize.py"))
    if is_fish:
        from transformers import PreTrainedTokenizerFast

        tok = PreTrainedTokenizerFast(tokenizer_file=os.path.join(path, "tokenizer.json"))
        normalize, eos = load_normalizer(path), 0
    else:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(path)
        eos = tok.eos_token_id if tok.eos_token_id is not None else tok.bos_token_id
        normalize = lambda t: t  # noqa: E731
    net = AutoModelForCausalLM.from_pretrained(path, dtype=dtype or torch.float32).to(device)
    net.train(train)
    return Causal(path, net, tok, normalize, eos, is_fish)
