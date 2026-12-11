"""Run under the torchtitan python: print the model dimensions of a recipe, read from torchtitan's own config objects (never typed by hand)."""
import dataclasses, json, sys
sys.path.insert(0, sys.argv[1])        # vendor/titan
import titan_recipes as R
cfg = getattr(R, sys.argv[2])()
m = cfg.model
l0 = m.layers[0]
d = {"layers": len(m.layers), "hidden": m.dim, "vocab": m.tok_embeddings.num_embeddings, "ffn": l0.feed_forward.w2.in_features,
     "heads": l0.attention.n_heads, "kv_heads": l0.attention.qkv_linear.n_kv_heads, "head_dim": l0.attention.qkv_linear.head_dim,
     "gated_mlp": hasattr(l0.feed_forward, "w13") or hasattr(l0.feed_forward, "w3"), "qk_norm": l0.attention.qk_norm is not None,
     "seq": cfg.training.num_tokens_per_microbatch_per_dp_rank, "max_context_length": m.max_context_length,
     "model_class": type(m).__module__ + "." + type(m).__name__, "tp": cfg.parallelism.tensor_parallel_degree, "pp": cfg.parallelism.pipeline_parallel_degree}
print("DIMS " + json.dumps(d))
