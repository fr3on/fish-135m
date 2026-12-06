"""One scoring interface for every model, ours or a reference one, so a results table comes from a single code path.
A Scorer answers: given a question and its answer choices, how likely is each choice?"""

from typing import Callable, Protocol


class Scorer(Protocol):
    name: str
    params_m: int

    def score(
        self, context: str, choices: list[str]
    ) -> list[float]: ...  # total log-probability of each choice given the context


class CausalLMScorer:
    """Works for any causal LM given an `encode(text) -> ids` function and the ids to put in front of the text."""

    def __init__(
        self,
        model,
        encode: Callable[[str], list[int]],
        prefix_ids: list[int],
        name: str,
        device: str = "cuda",
        max_len: int = 1024,
        decode: Callable[[list[int]], str] | None = None,
    ):
        self.model, self.encode, self.prefix, self.name, self.device, self.max_len, self.decode = (
            model.eval(),
            encode,
            prefix_ids,
            name,
            device,
            max_len,
            decode,
        )
        self.params_m = sum(p.numel() for p in model.parameters()) // 10**6

    def score(self, context: str, choices: list[str]) -> list[float]:
        import torch

        ctx = self.encode(context)
        rows, starts = [], []
        for ch in choices:
            full = self.encode(context + " " + ch)
            k = (
                len(ctx) if full[: len(ctx)] == ctx else max(1, len(ctx) - 1)
            )  # first token of the choice
            ids = (self.prefix + full)[-self.max_len :]
            rows.append(ids)
            starts.append(len(ids) - (len(full) - k))
        longest = max(map(len, rows))
        x = torch.tensor([r + [0] * (longest - len(r)) for r in rows], device=self.device)
        with torch.no_grad():
            logp = torch.log_softmax(self.model(input_ids=x).logits.float(), -1)
        return [
            logp[j, s - 1 : len(r) - 1]
            .gather(1, torch.tensor(r[s:], device=self.device)[:, None])
            .sum()
            .item()
            for j, (r, s) in enumerate(zip(rows, starts))
        ]


def load_hf_scorer(model_id: str, device: str = "cuda") -> CausalLMScorer:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tk = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16).to(device)
    start = tk.bos_token_id if tk.bos_token_id is not None else tk.eos_token_id
    return CausalLMScorer(
        model,
        lambda s: tk(s, add_special_tokens=False)["input_ids"],
        [start] if start is not None else [],
        model_id,
        device,
        decode=lambda ids: tk.decode(ids),
    )


def load_fish_scorer(ckpt: str, cfg, tokenizer_dir: str, device: str = "cuda") -> CausalLMScorer:
    """our own model: config + weights + the tokenizer folder (which carries its text normaliser)"""
    import torch
    from ..plugins import load_builtin
    from ..registry import MODELS
    from ..tokenization import Tokenizer

    load_builtin()
    tk = Tokenizer(tokenizer_dir)
    model = MODELS.get(cfg.model.name)(cfg.model, cfg.data.seq)
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    model = model.bfloat16().to(device)
    return CausalLMScorer(model, tk.encode, [tk.eos_id], ckpt, device, decode=tk.decode)
