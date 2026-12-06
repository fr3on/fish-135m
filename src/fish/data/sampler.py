"""Random fixed-length blocks from per-group token files (bin/<dir>/<group>.bin, uint16), drawn according to a mix."""

import glob, os, pickle, json
from dataclasses import dataclass


@dataclass
class HeldOut:
    ids: list  # token ids per held-out document
    bytes: list  # utf-8 byte count per document


class BlockSampler:
    def __init__(self, data_dir: str, seq: int, seed: int):
        import numpy as np

        self.np = np
        self.seq = seq
        self.rng = np.random.default_rng(seed)
        files = sorted(glob.glob(f"{data_dir}/*.bin"))
        self.groups = [os.path.basename(f)[:-4] for f in files]
        if not self.groups:
            raise FileNotFoundError(f"no .bin files in {data_dir}: run the tokenize stage first")
        self._mm = {g: np.memmap(f, dtype=np.uint16, mode="r") for g, f in zip(self.groups, files)}
        self.blocks = {g: len(m) // seq for g, m in self._mm.items()}
        self.tokens = {g: n * seq for g, n in self.blocks.items()}
        self.eos = int(json.load(open(f"{data_dir}/eos.json"))["eos"])
        raw = pickle.load(open(f"{data_dir}/heldout.pkl", "rb"))
        self.heldout = {g: HeldOut(d["ids"], d["bytes"]) for g, d in raw.items()}

    def sample(self, n: int, mix: dict[str, float]):
        """n blocks, each from a group chosen with probability mix[group]; returns an int64 array (n, seq)"""
        np = self.np
        names = list(mix)
        p = np.array([mix[g] for g in names], dtype=float)
        picks = self.rng.choice(len(names), size=n, p=p / p.sum())
        out = np.empty((n, self.seq), dtype=np.int64)
        for i, k in enumerate(picks):
            g = names[k]
            start = int(self.rng.integers(self.blocks[g])) * self.seq
            out[i] = self._mm[g][start : start + self.seq]
        return out

    def get_state(self):
        return self.rng.bit_generator.state

    def set_state(self, state) -> None:
        self.rng.bit_generator.state = state
