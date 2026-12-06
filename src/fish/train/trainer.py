"""The training loop. Everything swappable (model, optimiser, schedule) comes from the registries, chosen by the config."""

import json, os, time
from ..config import Config, to_dict
from ..data.mixture import capped_mix, epochs_per_group
from ..data.sampler import BlockSampler
from ..optim.base import set_lr
from ..plugins import load_builtin
from ..registry import MODELS, OPTIMIZERS, SCHEDULES
from . import checkpoint
from .bpb import bits_per_byte


class Trainer:
    def __init__(self, cfg: Config, out: str, device: str = "cuda"):
        import torch

        load_builtin()
        self.cfg, self.out, self.device = cfg, out, device
        os.makedirs(out, exist_ok=True)
        t = cfg.train
        torch.manual_seed(t.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        self.accum = max(1, t.bs_tokens // (t.micro_batch * cfg.data.seq))
        self.step_tokens = self.accum * t.micro_batch * cfg.data.seq
        self.total_steps = int(t.tokens // self.step_tokens)
        self.sampler = BlockSampler(cfg.data.dir, cfg.data.seq, t.seed)
        self.mix = self._mix(cfg.data.mix)
        self.mix_final = self._mix(cfg.data.mix_final) if cfg.data.mix_final else self.mix
        self.model = MODELS.get(cfg.model.name)(cfg.model, cfg.data.seq).to(device)
        self.params = sum(p.numel() for p in self.model.parameters())
        if t.init_from:
            self.model.load_state_dict(torch.load(t.init_from, map_location=device))
            print("initialised from", t.init_from, flush=True)
        self.groups = OPTIMIZERS.get(cfg.optim.name)(self.model, cfg.optim)
        self.schedule = SCHEDULES.get(cfg.schedule.name)
        self.compiled = torch.compile(self.model) if t.compile else self.model
        self.step = 0
        self.ckpt = os.path.join(out, "ckpt.pt")
        print(
            f"params(M) {self.params // 10**6} step_tokens {self.step_tokens} accum {self.accum} total_steps {self.total_steps}",
            flush=True,
        )
        print(
            "mix",
            {g: round(v, 3) for g, v in self.mix.items()},
            "epochs",
            {
                g: round(e, 2)
                for g, e in epochs_per_group(
                    self.mix, self.sampler.tokens, self.step_tokens * self.total_steps
                ).items()
            },
            flush=True,
        )

    def _mix(self, weights: dict) -> dict:
        return capped_mix(
            weights,
            self.sampler.tokens,
            self.step_tokens * self.total_steps,
            self.cfg.data.max_epochs,
        )

    def _current_mix(self) -> dict:
        in_decay = self.step >= int(self.total_steps * (1 - self.cfg.schedule.decay_frac))
        return self.mix_final if (in_decay and self.cfg.data.mix_final) else self.mix

    def _train_step(self) -> tuple[float, float]:
        import torch

        set_lr(self.groups, self.schedule(self.step, self.total_steps, self.cfg.schedule))
        mix = self._current_mix()
        loss_sum = 0.0
        for _ in range(self.accum):
            x = torch.from_numpy(self.sampler.sample(self.cfg.train.micro_batch, mix)).to(
                self.device
            )
            with torch.autocast(self.device, dtype=torch.bfloat16):
                loss = self.compiled(input_ids=x, labels=x).loss / self.accum
            loss.backward()
            loss_sum += loss.item()
        gnorm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0).item()
        for g in self.groups:
            g.opt.step()
            g.opt.zero_grad(set_to_none=True)
        self.step += 1
        return loss_sum, gnorm

    def evaluate(self) -> dict[str, float]:
        return bits_per_byte(self.model, self.sampler.heldout, self.sampler.eos, self.device)

    def run(self) -> dict:
        resumed = checkpoint.load(self.ckpt, self.model, self.groups, self.device)
        if resumed:
            self.step, state = resumed
            self.sampler.set_state(state)
            print("resumed at step", self.step, flush=True)
        json.dump(to_dict(self.cfg), open(os.path.join(self.out, "config.json"), "w"), indent=1)
        log = open(os.path.join(self.out, "log.jsonl"), "a")
        t0 = time.time()
        start = self.step
        t = self.cfg.train
        self.model.train()

        def emit(rec):
            print(rec, flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()

        while self.step < self.total_steps:
            loss, gnorm = self._train_step()
            if self.step % 50 == 0:
                el = time.time() - t0
                emit(
                    dict(
                        step=self.step,
                        loss=round(loss, 4),
                        gnorm=round(gnorm, 3),
                        tok_per_s=int((self.step - start) * self.step_tokens / el),
                        hours=round(el / 3600, 3),
                    )
                )
            if self.step % t.eval_every == 0 or self.step == self.total_steps:
                emit(dict(step=self.step, bpb=self.evaluate()))
            if self.step % t.save_every == 0 or self.step == self.total_steps:
                checkpoint.save(
                    self.ckpt,
                    self.model,
                    self.groups,
                    self.step,
                    self.sampler.get_state(),
                    to_dict(self.cfg),
                )
        import torch

        result = dict(
            params=self.params, steps=self.step, seconds=time.time() - t0, final_bpb=self.evaluate()
        )
        json.dump(result, open(os.path.join(self.out, "results.json"), "w"), indent=1)
        torch.save(self.model.state_dict(), os.path.join(self.out, "model.pt"))
        print("TRAIN_DONE", flush=True)
        return result
