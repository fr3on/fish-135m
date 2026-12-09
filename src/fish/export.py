"""Export a finished run as a plain Hugging Face folder: model.safetensors + config.json that `transformers` loads, the tokenizer files,
and fish_normalize.py, because the Arabic text has to be normalised before it is tokenised (the tokenizer file alone does not do it).
The weights of the "llama" model are already stored under the transformers names, so nothing is renamed."""

import os, shutil

from .config import Config

NORMALIZER = '''"""Arabic normaliser used in pre-training. Apply it to the text before tokenising.
Removes diacritics and tatweel, merges the alef forms, maps alef maqsura to yaa, and only for text that is mostly Arabic."""
import re

_DIAC = re.compile("[\\u0610-\\u061a\\u064b-\\u065f\\u0670\\u06d6-\\u06ed\\u0640]")
_AR = re.compile(r"[\\u0600-\\u06ff]")


def normalize(t: str) -> str:
    letters = [c for c in t[:3000] if c.isalpha()]
    if sum(1 for c in letters if _AR.match(c)) / max(1, len(letters)) <= 0.5:
        return t
    t = _DIAC.sub("", t)
    return t.replace("\\u0623", "\\u0627").replace("\\u0625", "\\u0627").replace("\\u0622", "\\u0627").replace("\\u0649", "\\u064a")
'''
TOKENIZER_FILES = ("tokenizer.json", "fish_tokenizer.json", "tokenizer_meta.json")


def export_hf(ckpt: str, cfg: Config, tokenizer_dir: str, out: str, eos_id: int = 0) -> None:
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    m = cfg.model
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=m.vocab_size,
            hidden_size=m.hidden_size,
            intermediate_size=m.intermediate_size,
            num_hidden_layers=m.layers,
            num_attention_heads=m.heads,
            num_key_value_heads=m.heads,
            max_position_embeddings=cfg.data.seq,
            tie_word_embeddings=True,
            rms_norm_eps=1e-5,
            rope_theta=10000.0,
            bos_token_id=eos_id,
            eos_token_id=eos_id,
        )
    )
    state = torch.load(ckpt, map_location="cpu")
    model.load_state_dict({k.replace("_orig_mod.", ""): v for k, v in state.items()}, strict=True)
    os.makedirs(out, exist_ok=True)
    model.save_pretrained(out, safe_serialization=True)
    for name in TOKENIZER_FILES:
        shutil.copy(os.path.join(tokenizer_dir, name), os.path.join(out, name))
    with open(os.path.join(out, "fish_normalize.py"), "w") as f:
        f.write(NORMALIZER)
