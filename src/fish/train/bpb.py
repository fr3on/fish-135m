"""Bits per byte on held-out documents, per group. Comparable across tokenizers, because it divides by bytes of text, not tokens."""

import math


def bits_per_byte(
    model, heldout: dict, eos: int, device: str = "cuda", batch: int = 16, max_tokens: int = 1024
) -> dict[str, float]:
    import torch

    was_training = model.training
    model.eval()
    result = {}
    with torch.no_grad():
        for group, d in heldout.items():
            nll = 0.0
            nbytes = 0
            for i in range(0, len(d.ids), batch):
                docs = d.ids[i : i + batch]
                seqs = [[eos] + x[: max_tokens - 1] for x in docs]
                longest = max(map(len, seqs))
                ids = torch.tensor([s + [eos] * (longest - len(s)) for s in seqs], device=device)
                mask = torch.tensor(
                    [[1] * len(s) + [0] * (longest - len(s)) for s in seqs], device=device
                )
                with torch.autocast(device, dtype=torch.bfloat16):
                    logits = model(input_ids=ids).logits
                loss = torch.nn.functional.cross_entropy(
                    logits[:, :-1].float().reshape(-1, logits.size(-1)),
                    ids[:, 1:].reshape(-1),
                    reduction="none",
                ).view(len(seqs), -1)
                nll += (loss * mask[:, 1:]).sum().item()
                nbytes += sum(
                    d.bytes[i + j] for j, x in enumerate(docs) if len(x) <= max_tokens - 1
                )  # same convention as the overnight run
            result[group] = nll / math.log(2) / max(1, nbytes)
    if was_training:
        model.train()
    return result
