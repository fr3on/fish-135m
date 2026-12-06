"""Stages and manifests. Each stage (download, prep, tokenize, train, eval, finetune) writes its outputs into one folder plus manifest.json.
A stage is skipped when its manifest already holds the same key, where key = hash(stage name, the config it depends on, the manifests of its inputs, code version).
That makes the pipeline restartable, and tells you exactly which results came from which settings and data."""

import hashlib, json, os, time
from typing import Callable


def code_version() -> str:
    """hash of every .py file in this package: changes whenever the code changes, committed or not, and needs no git"""
    root = os.path.dirname(os.path.abspath(__file__))
    h = hashlib.sha256()
    for dirpath, dirs, files in sorted(os.walk(root)):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        for f in sorted(files):
            if f.endswith(".py"):
                h.update(os.path.relpath(os.path.join(dirpath, f), root).encode())
                h.update(open(os.path.join(dirpath, f), "rb").read())
    return h.hexdigest()[:12]


def read_manifest(folder: str) -> dict | None:
    p = os.path.join(folder, "manifest.json")
    return json.load(open(p)) if os.path.exists(p) else None


def stage_key(name: str, cfg_part: dict, inputs: list[str], code: str) -> str:
    h = hashlib.sha256()
    h.update(name.encode())
    h.update(json.dumps(cfg_part, sort_keys=True).encode())
    h.update(code.encode())
    for folder in inputs:
        m = read_manifest(folder)
        if m is None:
            raise RuntimeError(f"input stage '{folder}' has no manifest: run it first")
        h.update(m["key"].encode())
    return h.hexdigest()[:16]


def run_stage(
    name: str,
    folder: str,
    cfg_part: dict,
    inputs: list[str],
    fn: Callable[[str], None],
    code: str | None = None,
    force: bool = False,
) -> dict:
    code = code if code is not None else code_version()
    key = stage_key(name, cfg_part, inputs, code)
    old = read_manifest(folder)
    if old and old.get("key") == key and old.get("status") == "done" and not force:
        print(f"[{name}] up to date ({key}), skipping")
        return old
    os.makedirs(folder, exist_ok=True)
    t0 = time.time()
    fn(folder)
    files = {
        f: os.path.getsize(os.path.join(folder, f))
        for f in sorted(os.listdir(folder))
        if f != "manifest.json" and os.path.isfile(os.path.join(folder, f))
    }
    m = {
        "stage": name,
        "key": key,
        "status": "done",
        "config": cfg_part,
        "inputs": inputs,
        "code": code,
        "seconds": round(time.time() - t0, 1),
        "files": files,
    }
    json.dump(m, open(os.path.join(folder, "manifest.json"), "w"), indent=1)
    return m
