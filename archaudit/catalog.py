"""The prior: public model architectures. Entries that share every dimension are merged (aliases kept)."""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT = os.path.join(os.path.dirname(HERE), "catalog", "models.json")


def load(path=None):
    d = json.load(open(path or DEFAULT))
    merged = {}
    for m in d["models"]:
        key = (m.get("kind"), m.get("layers"), m.get("hidden"), m.get("ffn"), m.get("heads"), m.get("kv_heads"), m.get("vocab"),
               m.get("gated_mlp"), m.get("experts"), m.get("top_k"), m.get("expert_ffn"), m.get("head_dim"))
        if key in merged:
            merged[key]["aliases"].append(m["name"])
        else:
            m = dict(m)
            m["aliases"] = []
            merged[key] = m
    return list(merged.values())


def dense_params(m, qk_norm=False):
    """Parameter count of a dense decoder (Llama-style: separate q/k/v/o, RMSNorm weights only, no biases) from catalog dimensions.
    Returns (total, per_layer, embedding_and_head, replicated_norms). None if a needed dimension is missing."""
    h, L, f, nh, kv, V = m.get("hidden"), m.get("layers"), m.get("ffn"), m.get("heads"), m.get("kv_heads"), m.get("vocab")
    d = m.get("head_dim") or (h // nh if h and nh else None)
    if not all((h, L, f, nh, kv, V, d)):
        return None
    attn = h * nh * d + 2 * h * kv * d + nh * d * h
    mlp = (3 if m.get("gated_mlp") else 2) * h * f
    norms = 2 * h + (2 * d if qk_norm else 0)
    per_layer = attn + mlp + norms
    emb = V * h * (1 if m.get("tied_embeddings") else 2)
    total = L * per_layer + emb + h
    return {"total": total, "per_layer": per_layer, "embedding_and_head": emb, "norm_params": L * 2 * h + h, "attn": attn, "mlp": mlp}
