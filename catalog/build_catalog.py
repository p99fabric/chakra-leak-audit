#!/usr/bin/env python3
"""Build catalog/models.json from a directory of model-definition JSON files (hyperparameters only; no weights).

    python3 catalog/build_catalog.py <dir with *.json> > catalog/models.json

Each entry keeps the architecture dimensions and, when the source file gives one, the public config URL and its SHA-256.
Dimensions are published facts about public models. Entries are NOT re-verified here against the upstream configs; where the source
file recorded a config hash it is kept so a reader can check.
"""
import glob, json, os, sys


def kind(d):
    if d.get("ssm") or d.get("layer_pattern"):
        return "hybrid_ssm"
    if d.get("mla"):
        return "mla"
    if d.get("num_experts"):
        return "moe"
    return "dense"


def entry(name, d):
    heads = d.get("attn_heads")
    out = {
        "name": name, "kind": kind(d), "layers": d.get("num_blocks"), "hidden": d.get("hidden"), "ffn": d.get("feedforward"),
        "heads": heads, "head_dim": d.get("attn_size"), "kv_heads": d.get("kv_heads") or heads, "vocab": d.get("vocab_size"),
        "gated_mlp": bool(d.get("gated_mlp")), "tied_embeddings": d.get("tied_embeddings"),
        "experts": d.get("num_experts") or 0, "top_k": d.get("top_k") or 0, "expert_ffn": d.get("expert_feedforward"),
        "shared_experts": d.get("shared_experts") or 0, "shared_ffn": d.get("shared_feedforward"),
        "moe_layers": d.get("moe_layers"),
    }
    prov = d.get("provenance") or {}
    out["source"] = {"config_url": prov.get("config_url"), "config_sha256": prov.get("config_sha256")} if prov.get("config_url") else \
        {"note": "published hyperparameters as recorded in the source file; not re-verified here"}
    return {k: v for k, v in out.items() if v is not None}


def main(d):
    rows = []
    for f in sorted(glob.glob(os.path.join(d, "*.json"))):
        name = os.path.basename(f)[:-5]
        rows.append(entry(name, json.load(open(f))))
    json.dump({"format": "model-catalog/1", "models": rows}, sys.stdout, indent=1)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main(sys.argv[1])
