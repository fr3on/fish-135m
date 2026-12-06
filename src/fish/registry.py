"""Registries: every swappable part (model, optimiser, schedule, benchmark task, text normaliser) is a named entry.
Adding a part = write one function and decorate it; no other file changes. A config chooses parts by name."""

from typing import Callable


class Registry:
    def __init__(self, kind: str):
        self.kind = kind
        self._items: dict[str, Callable] = {}

    def register(self, name: str):
        def deco(fn):
            if name in self._items:
                raise KeyError(f"{self.kind} '{name}' is already registered")
            self._items[name] = fn
            return fn

        return deco

    def get(self, name: str) -> Callable:
        if name not in self._items:
            raise KeyError(f"unknown {self.kind} '{name}'; available: {sorted(self._items)}")
        return self._items[name]

    def names(self) -> list[str]:
        return sorted(self._items)


MODELS = Registry("model")
OPTIMIZERS = Registry("optimizer")
SCHEDULES = Registry("schedule")
TASKS = Registry("benchmark task")
NORMALIZERS = Registry("normalizer")
