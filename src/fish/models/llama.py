"""Llama-style decoder with tied embeddings, built from the Hugging Face implementation (tested, loads in every tool).
Signature for registered models: fn(cfg: ModelCfg, seq: int) -> torch.nn.Module."""

from ..config import ModelCfg
from ..registry import MODELS


@MODELS.register("llama")
def build_llama(cfg: ModelCfg, seq: int):
    from transformers import LlamaConfig, LlamaForCausalLM

    return LlamaForCausalLM(
        LlamaConfig(
            vocab_size=cfg.vocab_size,
            hidden_size=cfg.hidden_size,
            intermediate_size=cfg.intermediate_size,
            num_hidden_layers=cfg.layers,
            num_attention_heads=cfg.heads,
            num_key_value_heads=cfg.heads,
            max_position_embeddings=seq,
            tie_word_embeddings=True,
            rms_norm_eps=1e-5,
            rope_theta=10000.0,
            attn_implementation="sdpa",
        )
    )
