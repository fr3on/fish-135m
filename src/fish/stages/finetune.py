"""Supervised fine-tune on prompt/target pairs (the citation data): loss only on the answer tokens.
Each example: ids = [EOS] + encode(prompt + newline) + encode(target) + [EOS], Arabic normalisation forced on both parts (the same as at test time).
Examples longer than max_len are dropped. The share of 'absent' examples (target NOT FOUND) can be set, because too many of them taught the earlier model to refuse."""

import gzip, json, math, os, random


def load_pairs(path: str) -> list[dict]:
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as f:
        return [json.loads(l) for l in f]


def select(rows: list[dict], absent_frac: float, seed: int) -> list[dict]:
    """keep all present examples and sample absent ones so that they make up absent_frac of the result"""
    rng = random.Random(seed)
    present = [r for r in rows if "NOT FOUND" not in r["target"]]
    absent = [r for r in rows if "NOT FOUND" in r["target"]]
    k = min(len(absent), int(round(len(present) * absent_frac / (1 - absent_frac))))
    out = present + rng.sample(absent, k)
    rng.shuffle(out)
    return out


class HFTokenizer:
    """the small interface the fine-tune and the citation test need, for a Hugging Face tokenizer (reference models: no Arabic normalisation)"""

    def __init__(self, name: str):
        from transformers import AutoTokenizer

        self._tk = AutoTokenizer.from_pretrained(name)
        self.eos_id = (
            self._tk.eos_token_id if self._tk.eos_token_id is not None else self._tk.bos_token_id
        )

    def encode(self, text: str, force_normalize: bool = False) -> list[int]:
        return self._tk(text, add_special_tokens=False)["input_ids"]

    def decode(self, ids: list[int]) -> str:
        return self._tk.decode(ids)


def finetune(
    cfg,
    init: str,
    tokenizer_dir: str,
    data: str,
    out: str,
    epochs: int = 3,
    lr: float = 1e-4,
    absent_frac: float = 0.15,
    micro: int = 2,
    accum: int = 8,
    max_len: int = 2048,
    seed: int = 0,
    device: str = "cuda",
    holdout: int = 0,
    limit: int = 0,
    hf: str = "",
    fit_with: str = "",
) -> dict:
    """hf: name of a Hugging Face causal LM to start from instead of a fish checkpoint (a control: same data, different base model).
    holdout: the last N examples (after the shuffle) are never trained on and are saved to <out>/holdout.jsonl. limit: train on the first N of the rest."""
    import torch
    from ..plugins import load_builtin
    from ..registry import MODELS
    from ..tokenization import Tokenizer

    load_builtin()
    torch.manual_seed(seed)
    tk = HFTokenizer(hf) if hf else Tokenizer(tokenizer_dir)
    os.makedirs(out, exist_ok=True)
    rows = select(load_pairs(data), absent_frac, seed)
    if holdout:
        with open(os.path.join(out, "holdout.jsonl"), "w") as f:
            for r in rows[-holdout:]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        rows = rows[:-holdout]
    if fit_with:  # keep only examples that fit max_len under EVERY listed tokenizer ("fish:DIR" or a Hugging Face name), so all models train on the same examples
        others = [
            Tokenizer(x[5:]) if x.startswith("fish:") else HFTokenizer(x)
            for x in fit_with.split(",")
        ]
        rows = [
            r
            for r in rows
            if all(
                len([o.eos_id] + o.encode(r["prompt"] + "\n", force_normalize=True))
                + len(o.encode(r["target"], force_normalize=True))
                + 1
                <= max_len
                for o in others
            )
        ]
    if limit:
        rows = rows[:limit]
    ex = []
    for r in rows:
        p = [tk.eos_id] + tk.encode(r["prompt"] + "\n", force_normalize=True)
        t = tk.encode(r["target"], force_normalize=True) + [tk.eos_id]
        if len(p) + len(t) <= max_len:
            ex.append((p, t))
    print(
        f"examples {len(ex)} of {len(rows)} (dropped {len(rows) - len(ex)} longer than {max_len}); absent share {sum('NOT FOUND' in r['target'] for r in rows) / len(rows):.2f}",
        flush=True,
    )
    if hf:
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(hf, torch_dtype=torch.float32).to(device)
    else:
        model = MODELS.get(cfg.model.name)(cfg.model, max_len).to(device)
        model.load_state_dict(torch.load(init, map_location=device))
    model.train()
    opt = torch.optim.AdamW(
        model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.0, fused=True
    )
    steps = epochs * math.ceil(len(ex) / (micro * accum))
    step = 0
    log = []
    warm = max(1, steps // 20)
    for ep in range(epochs):
        random.Random(seed + ep).shuffle(ex)
        for s in range(0, len(ex), micro * accum):
            batch = ex[s : s + micro * accum]
            tokens = sum(len(t) for _, t in batch)
            loss_sum = 0.0
            for m in range(0, len(batch), micro):
                chunk = batch[m : m + micro]
                longest = max(len(p) + len(t) for p, t in chunk)
                ids = torch.full((len(chunk), longest), tk.eos_id, dtype=torch.long)
                labels = torch.full((len(chunk), longest), -100, dtype=torch.long)
                for j, (p, t) in enumerate(chunk):
                    ids[j, : len(p) + len(t)] = torch.tensor(p + t)
                    labels[j, len(p) : len(p) + len(t)] = torch.tensor(t)
                ids, labels = ids.to(device), labels.to(device)
                with torch.autocast(device, dtype=torch.bfloat16):
                    logits = model(input_ids=ids).logits
                loss = (
                    torch.nn.functional.cross_entropy(
                        logits[:, :-1].float().reshape(-1, logits.size(-1)),
                        labels[:, 1:].reshape(-1),
                        ignore_index=-100,
                        reduction="sum",
                    )
                    / tokens
                )
                loss.backward()
                loss_sum += loss.item()
            for g in opt.param_groups:
                g["lr"] = (
                    lr
                    * min(1.0, (step + 1) / warm)
                    * max(0.05, 0.5 * (1 + math.cos(math.pi * step / steps)))
                )
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 10 == 0 or step == steps:
                print(f"epoch {ep + 1} step {step}/{steps} loss {loss_sum:.4f}", flush=True)
                log.append((step, loss_sum))
    torch.save(model.state_dict(), os.path.join(out, "model.pt"))
    if hf:
        model.save_pretrained(os.path.join(out, "hf"))
        tk._tk.save_pretrained(os.path.join(out, "hf"))
    json.dump(
        {"examples": len(ex), "epochs": epochs, "lr": lr, "absent_frac": absent_frac, "log": log},
        open(os.path.join(out, "finetune.json"), "w"),
    )
    return {"examples": len(ex), "steps": steps}
