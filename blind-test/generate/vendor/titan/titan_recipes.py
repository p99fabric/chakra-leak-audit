"""Recipes for titan_run.py: torchtitan's own recipes with the attention backend CPU-friendly (sdpa) and a small sequence, so the model's FSDP2 collectives can be recorded on a laptop.
The model definitions, parallelism code and FSDP2 application are torchtitan's; only the attention backend, sequence length, token count, steps and (optionally) the model flavor are changed."""
from dataclasses import replace
from torchtitan.models.llama3 import build_model_config
from torchtitan_recipes.tests.models.llama3 import llama3_debugmodel


def _flavor(flavor, seq, tokens_per_dp_rank=None, **par):
    cfg = llama3_debugmodel(seq_len=seq, attn_backend="flex")
    if flavor != "debugmodel":
        cfg = replace(cfg, model=build_model_config(flavor, seq_len=seq, attn_backend="flex", parallelism=cfg.parallelism))
    tr = replace(cfg.training, steps=1, **({"num_tokens_per_microbatch_per_dp_rank": tokens_per_dp_rank or seq}))
    return replace(cfg, training=tr, activation_remat=None)     # activation recomputation adds no collectives (checked in the toy dry run) and torch_remat does not run under fake tensors


def llama3_debug_sdpa():
    return _flavor("debugmodel", 256)


def llama3_8b_short():
    return _flavor("8B", 64, 64)


def llama3_70b_short():
    return _flavor("70B", 64, 64)


def _qwen3(flavor, seq):
    from torchtitan.models.qwen3 import build_model_config as qwen_cfg
    cfg = llama3_debugmodel(seq_len=seq, attn_backend="flex")          # reuse the debug recipe's local dataset, optimizer, loss; swap in the Qwen3 model
    try:
        model = qwen_cfg(flavor, seq_len=seq, parallelism=cfg.parallelism, attn_backend="flex")
    except TypeError:
        model = qwen_cfg(flavor, seq_len=seq, parallelism=cfg.parallelism)
    tr = replace(cfg.training, steps=1, num_tokens_per_microbatch_per_dp_rank=seq)
    return replace(cfg, model=model, training=tr, activation_remat=None)


def qwen3_8b_short():
    return _qwen3("8B", 64)


def qwen3_32b_short():
    return _qwen3("32B", 64)
