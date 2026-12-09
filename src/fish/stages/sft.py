"""Supervised fine-tuning on prompt and response pairs (full fine-tune on one GPU, loss on the response only).

Data: .jsonl or .jsonl.gz, one object per line with "prompt" and "response" (also accepted: "instruction"/"output",
"question"/"answer"). Each example is  [eos] + tokens(template(prompt)) + tokens(response) + [eos]. For a Fish model the
Arabic normaliser is applied as in pre-training and eos is token 0; other Hugging Face models get raw text and their own
end-of-text token. Use the same template when you generate from the result.

Weights stay in float32, the forward pass runs in bfloat16 autocast (about 3.7 times faster than float32 on an R9700,
with stable weights). The learning rate warms up, then follows a cosine down to 10% of its peak. The best checkpoint by
holdout loss is saved as <out>/best, the last one as <out>/final, both as Hugging Face folders.
Everything that needs torch is imported inside sft(), so the helpers here can be tested without it."""

import glob, gzip, json, math, os, random, shutil, time

KEYS = (("prompt", "response"), ("instruction", "output"), ("question", "answer"))
FISH_FILES = (
    "tokenizer.json",
    "tokenizer_meta.json",
    "fish_tokenizer.json",
    "fish_normalize.py",
    "model_config.json",
)


def read_pairs(path: str) -> list[tuple[str, str]]:
    op = gzip.open if path.endswith(".gz") else open
    rows = []
    with op(path, "rt", encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            r = json.loads(line)
            for a, b in KEYS:
                if a in r and b in r:
                    rows.append((str(r[a]), str(r[b])))
                    break
            else:
                raise ValueError(
                    f"line {n}: need prompt/response (or instruction/output, question/answer), got {list(r)}"
                )
    return rows


def split_holdout(rows: list, holdout: int, seed: int) -> tuple[list, list]:
    rows = rows[:]
    random.Random(seed).shuffle(rows)
    hold = rows[-holdout:] if holdout else []
    return rows[: len(rows) - len(hold)], hold


def build_examples(encode, eos: int, template: str, rows, max_len: int):
    """(prompt ids, response ids) pairs; examples longer than max_len are dropped. Returns (examples, dropped)."""
    out, dropped = [], 0
    for p, r in rows:
        pi = [eos] + encode(template.format(prompt=p))
        ri = encode(r) + [eos]
        if len(pi) + len(ri) > max_len:
            dropped += 1
        else:
            out.append((pi, ri))
    return out, dropped


def make_batches(examples: list, micro: int, seed: int, epoch: int) -> list[list]:
    """shuffle, sort by length inside chunks of 32 batches (less padding), then shuffle the batches"""
    ex = examples[:]
    random.Random(seed + epoch).shuffle(ex)
    chunk, out = micro * 32, []
    for s in range(0, len(ex), chunk):
        c = sorted(ex[s : s + chunk], key=lambda e: len(e[0]) + len(e[1]))
        out += [c[i : i + micro] for i in range(0, len(c), micro)]
    random.Random(seed + 1000 + epoch).shuffle(out)
    return out


def total_steps(n: int, micro: int, accum: int, epochs: float) -> int:
    per_epoch = math.ceil(math.ceil(n / micro) / accum)
    return max(1, int(round(per_epoch * epochs)))


def lr_at(step: int, total: int, warm: int, lr: float) -> float:
    if step < warm:
        return lr * (step + 1) / warm
    prog = (step - warm) / max(1, total - warm)
    return lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog)))


def sft(
    model: str,
    data: str,
    out: str,
    template: str = "{prompt}\n",
    epochs: float = 3,
    lr: float = 3e-5,
    micro: int = 8,
    accum: int = 4,
    max_len: int = 1024,
    holdout: int = 200,
    eval_every: int = 100,
    warmup: float = 0.05,
    weight_decay: float = 0.0,
    max_examples: int = 0,
    samples: int = 3,
    seed: int = 0,
    device: str = "cuda",
) -> dict:
    import torch
    from .. import hf

    random.seed(seed)
    torch.manual_seed(seed)
    lm = hf.load(model, torch.float32, device, train=True)
    net, eos = lm.model, lm.eos
    if not lm.is_fish:
        print(f"not a Fish model: raw text, start and end token {eos}", flush=True)
    rows = read_pairs(data)
    if max_examples:
        rows = rows[:max_examples]
    train_rows, hold_rows = split_holdout(rows, holdout, seed)
    train, d1 = build_examples(lm.encode, eos, template, train_rows, max_len)
    hold, d2 = build_examples(lm.encode, eos, template, hold_rows, max_len)
    if not train:
        raise ValueError("no training examples left; check max_len and the data")
    resp = sum(len(r) for _, r in train)
    print(
        f"train {len(train)} (dropped {d1} longer than {max_len}), holdout {len(hold)} (dropped {d2}); "
        f"{resp / 1e6:.2f}M response tokens, mean example {sum(len(p) + len(r) for p, r in train) / len(train):.0f} tokens",
        flush=True,
    )
    dtype_type = device.split(":")[0]
    decay = [p for p in net.parameters() if p.ndim >= 2]
    other = [p for p in net.parameters() if p.ndim < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": weight_decay}, {"params": other, "weight_decay": 0.0}],
        lr=lr,
        betas=(0.9, 0.95),
        fused=dtype_type == "cuda",
    )

    def collate(batch):
        n = max(len(p) + len(r) for p, r in batch)
        ids = torch.full((len(batch), n), eos, dtype=torch.long)
        lab = torch.full((len(batch), n), -100, dtype=torch.long)
        att = torch.zeros((len(batch), n), dtype=torch.long)
        for j, (p, r) in enumerate(batch):
            L = len(p) + len(r)
            ids[j, :L] = torch.tensor(p + r)
            lab[j, len(p) : L] = torch.tensor(r)
            att[j, :L] = 1
        return ids.to(device), lab.to(device), att.to(device)

    def loss_sum(batch):
        ids, lab, att = collate(batch)
        with torch.autocast(dtype_type, dtype=torch.bfloat16):
            logits = net(input_ids=ids, attention_mask=att).logits
        return torch.nn.functional.cross_entropy(
            logits[:, :-1].float().reshape(-1, logits.size(-1)),
            lab[:, 1:].reshape(-1),
            ignore_index=-100,
            reduction="sum",
        ), int((lab[:, 1:] != -100).sum())

    @torch.no_grad()
    def evaluate():
        if not hold:
            return None
        net.eval()
        tot = n = 0
        for s in range(0, len(hold), micro * 2):
            l, c = loss_sum(hold[s : s + micro * 2])
            tot += l.item()
            n += c
        net.train()
        return tot / max(1, n)

    os.makedirs(out, exist_ok=True)
    logf = open(os.path.join(out, "log.jsonl"), "w")

    def save(name):
        d = os.path.join(out, name)
        net.save_pretrained(d)
        if lm.is_fish:
            for f in glob.glob(os.path.join(lm.path, "*")):
                if os.path.basename(f) in FISH_FILES:
                    shutil.copy(f, d)
        else:
            lm.tokenizer.save_pretrained(d)
        with open(os.path.join(d, "sft_config.json"), "w") as f:
            json.dump(
                {
                    "template": template,
                    "base": model,
                    "epochs": epochs,
                    "lr": lr,
                    "micro": micro,
                    "accum": accum,
                    "seed": seed,
                },
                f,
                indent=1,
            )

    total = total_steps(len(train), micro, accum, epochs)
    warm = max(1, int(total * warmup))
    base = evaluate()
    print(
        f"steps {total}, effective batch {micro * accum} examples; holdout loss before: "
        + (f"{base:.4f}" if base is not None else "n/a"),
        flush=True,
    )
    best = base if base is not None else float("inf")
    step, seen, t0, ep, done = 0, 0, time.time(), 0, False
    while not done:
        batches = make_batches(train, micro, seed, ep)
        for g in range(0, len(batches), accum):
            group = batches[g : g + accum]
            ntok = sum(len(r) for b in group for _, r in b)
            run = 0.0
            for b in group:
                l, _ = loss_sum(b)
                (l / ntok).backward()
                run += l.item()
                seen += sum(len(p) + len(r) for p, r in b)
            for pg in opt.param_groups:
                pg["lr"] = lr_at(step, total, warm, lr)
            gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 10 == 0 or step == total:
                el = time.time() - t0
                print(
                    f"step {step}/{total} ep {ep + 1} loss {run / ntok:.4f} gnorm {gn:.2f} lr {lr_at(step - 1, total, warm, lr):.2e} {seen / el / 1000:.1f}k tok/s",
                    flush=True,
                )
                logf.write(
                    json.dumps(
                        {"step": step, "loss": run / ntok, "gnorm": float(gn), "tok_s": seen / el}
                    )
                    + "\n"
                )
                logf.flush()
            if (eval_every and step % eval_every == 0) or step == total:
                v = evaluate()
                if v is not None:
                    print(
                        f"   holdout loss {v:.4f} (ppl {math.exp(v):.2f})"
                        + ("  <- best" if v < best else ""),
                        flush=True,
                    )
                    logf.write(json.dumps({"step": step, "holdout_loss": v}) + "\n")
                    logf.flush()
                    if v < best:
                        best = v
                        save("best")
            if step >= total:
                done = True
                break
        ep += 1
    save("final")
    print(
        f"saved {out}/final" + (f" and {out}/best (holdout loss {best:.4f})" if hold else ""),
        flush=True,
    )
    if hold and samples:
        net.eval()
        print("\nsamples from the holdout (greedy):")
        for p, r in random.Random(1).sample(hold_rows, min(samples, len(hold_rows))):
            ids = torch.tensor([[eos] + lm.encode(template.format(prompt=p))], device=device)
            with torch.no_grad(), torch.autocast(dtype_type, dtype=torch.bfloat16):
                o = net.generate(
                    ids,
                    attention_mask=torch.ones_like(ids),
                    pad_token_id=eos,
                    eos_token_id=eos,
                    do_sample=False,
                    max_new_tokens=80,
                    repetition_penalty=1.1,
                )
            print(
                f"--- prompt:    {p[:200]}\n    model:     {lm.decode(o[0, ids.shape[1] :])[:300]}\n    reference: {r[:300]}"
            )
    return {
        "steps": total,
        "examples": len(train),
        "best_holdout_loss": None if best == float("inf") else best,
    }
