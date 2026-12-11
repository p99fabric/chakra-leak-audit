"""What else a trace gives away, beyond the architecture fields: a ledger of facts a team might consider private, each with how it is read and how sure we are.

Tiers: read (the file states it), derived (arithmetic on read values), inferred (needs a stated assumption or an outside table), not exposed.
Nothing here uses weights or data; a trace holds neither.
"""
import re, collections

# parts of an operator name that identify software choices
MARKERS = {
    "optimizer": [("MegatronDistributedFusedAdam", "Megatron distributed fused Adam"), ("FusedAdam", "fused Adam"), ("Adam", "an Adam-family optimizer"), ("SGD", "SGD"), ("Lion", "Lion"), ("Adafactor", "Adafactor")],
    "framework": [("transformer_engine", "NVIDIA Transformer Engine"), ("TELayer", "NVIDIA Transformer Engine"), ("te_gemm", "NVIDIA Transformer Engine"), ("megatron", "Megatron"), ("nemo", "NeMo"), ("deepspeed", "DeepSpeed"), ("FSDP", "PyTorch FSDP"), ("fully_shard", "PyTorch FSDP2")],
    "attention": [("flash", "a flash-attention kernel"), ("fmha", "a fused attention kernel"), ("FusedAttn", "a fused attention kernel"), ("sdpa", "scaled-dot-product attention")],
    "numerics": [("fp8", "FP8 kernels"), ("FP8", "FP8 kernels"), ("e4m3", "FP8 kernels")],
    "moe": [("router", "a mixture-of-experts router"), ("expert", "expert layers"), ("topk", "top-k routing")],
    "position": [("rotary", "rotary position embedding"), ("rope", "rotary position embedding")],
}
# bf16 dense peak, TFLOP/s per GPU (public datasheet figures, rounded)
PEAK_TFLOPS = {"A100": 312, "H100/H200": 989, "B200": 2250}


def scan_file(path, max_names=60):
    """Metadata, operator-name markers, GPU time and collective durations of one rank file. Reads the file in place."""
    from .vendor import chakra_et as CE
    s = CE.summarize(path)
    out = {"meta": s.get("meta", {}), "gpu_stream_us": s.get("gpu_stream_us", {}), "events": s.get("events", [])}
    names = collections.Counter()
    try:
        for msg in CE.read_messages(path):
            for f, w, v in CE.fields(msg):
                if f == 2 and isinstance(v, (bytes, bytearray)):
                    n = bytes(v).decode("latin1")
                    if not n.startswith("##"):
                        names[re.sub(r"\d+", "#", n)[:90]] += 1
                    break
    except Exception:
        pass
    found = {}
    for cat, pats in MARKERS.items():
        hits = {}
        for pat, label in pats:
            n = sum(c for name, c in names.items() if pat.lower() in name.lower())
            if n:
                hits[label] = hits.get(label, 0) + n
        if hits:
            found[cat] = hits
    out["markers"] = found
    out["distinct_op_names"] = len(names)
    return out


def _median(x):
    x = sorted(x)
    return x[len(x) // 2] if x else None


def build(res, scan=None):
    """The ledger, as a list of rows {item, exposed, value, how, tier}."""
    f, L = res["fields"], res["layout"]
    v = lambda d, k: (d.get(k) or {}).get("value")
    rows = []
    add = lambda item, exposed, value, how, tier: rows.append({"item": item, "exposed": exposed, "value": value, "how": how, "tier": tier})
    h, n_l, tp, M = v(f, "hidden"), v(f, "layers"), v(L, "tp"), v(L, "microbatches")
    tokens = v(f, "tokens_per_microbatch")
    add("model family (dense / mixture-of-experts)", "yes", "mixture-of-experts" if v(L, "moe") else "dense", "all-to-all and expert-sized collectives", "read")
    add("layers", "yes" if n_l else "per stage only", n_l if n_l else v(f, "layers_per_stage"), "count of attention-side collectives", "read")
    add("hidden size", "yes" if h else "a short list", h if h else (f.get("hidden") or {}).get("values"), "message size / tokens, or the embedding weight shape in the file", "read" if (f.get("hidden") or {}).get("status") == "exact" else "derived")
    add("tensor / sequence parallel layout", "yes", tp, "group size of the all-gather / reduce-scatter pairs", "read")
    add("tokens per micro-batch (sequence length x micro-batch)", "yes" if tokens else "no", tokens, "loss all-reduce size", "read")
    add("micro-batches per step (so global batch with the data-parallel degree)", "yes" if M else "no", M, "repeat count of the collective sequence", "derived")
    add("activation recomputation (layers recomputed)", "yes" if v(L, "recompute_layers") is not None else "no", v(L, "recompute_layers"), "extra all-gather / reduce-scatter per recomputed layer", "derived")
    if v(f, "moe_top_k"):
        add("experts per token (top-k)", "yes", v(f, "moe_top_k"), "all-to-all message size / activation shard", "derived")
        add("number of experts", "no, only a multiple of the expert-parallel group", v(L, "ep"), "", "not exposed")
    if v(L, "dp"):
        add("data-parallel degree", "yes", v(L, "dp"), "group size of the gradient collectives", "read")
    if v(f, "grad_buffer_bytes"):
        add("parameter count (per tensor-parallel rank)", "yes", v(f, "grad_buffer_bytes"), "size of the gradient reduce-scatter", "read")
    # parameter count estimate for dense models from hidden and layers alone
    if h and n_l and not v(L, "moe"):
        lo, hi = n_l * 10 * h * h, n_l * 16 * h * h
        add("parameter count of the transformer blocks", "a range", f"{lo / 1e9:.0f}-{hi / 1e9:.0f} billion", "10-16 x hidden^2 per layer (gated or plain MLP, plain or grouped attention); add the embedding if the vocabulary is read", "inferred")
    cands = [c["name"] for c in res.get("candidates", [])]
    if cands:
        add("which published architecture it matches", "yes" if len(cands) <= 3 else "a short list", cands[:6], "catalog of public models", "inferred")
    elif res.get("family"):
        add("which published architecture it matches", "none matches", None, "the dimensions above are still read: a custom model is exposed by its sizes, not its name", "read")
    if scan:
        meta = scan["meta"]
        if meta.get("time"):
            add("when the run was captured", "yes", meta.get("time"), "capture time stamped in the file's metadata", "read")
        mk = scan["markers"]
        for cat, label in (("framework", "training framework"), ("optimizer", "optimizer"), ("attention", "attention kernel"), ("numerics", "numeric format"), ("position", "position embedding")):
            if cat in mk:
                add(label, "yes", ", ".join(mk[cat]), "operator and kernel names recorded in the file", "read")
        gpu = scan["gpu_stream_us"]
        comp = max(gpu.values()) if gpu else 0
        evs = scan["events"]
        comm = sum(e.get("dur_us") or 0 for e in evs)
        if comp:
            add("GPU compute time in the traced step", "yes", f"{comp / 1e6:.1f} s", "kernel durations", "read")
        if comm:
            add("time spent in collectives in the traced step", "yes", f"{comm / 1e6:.1f} s", "collective durations (includes waiting for other ranks)", "read")
        # achieved compute rate -> GPU generation
        if comp and h and n_l and tokens and M and tp and not v(L, "moe"):
            r = v(L, "recompute_layers") or 0
            flops_lo = (6 * n_l * 10 * h * h * tokens * M + 2 * 10 * h * h * tokens * M * r) / tp
            flops_hi = (6 * n_l * 16 * h * h * tokens * M + 2 * 16 * h * h * tokens * M * r) / tp
            tf_lo, tf_hi = flops_lo / (comp / 1e6) / 1e12, flops_hi / (comp / 1e6) / 1e12
            add("GPU generation", "inferred", f"achieved {tf_lo:.0f}-{tf_hi:.0f} TFLOP/s per GPU", "6 x parameters x tokens per step over GPU time, with the parameter range above; above the A100 peak (312) rules out A100", "inferred" if tf_lo > 312 else "inferred (weak)")
        # interconnect
        bw = collections.defaultdict(list)
        for e in evs:
            d, b, k = e.get("dur_us"), e.get("bytes"), e.get("comm_type")
            if not d or not b or not tp:
                continue
            if k == 2:      # all-gather: bytes is the input shard
                bw["all-gather"].append(b * (tp - 1) / (d * 1e-6) / 1e9)
            elif k == 7:    # reduce-scatter: bytes is the full input
                bw["reduce-scatter"].append(b * (tp - 1) / tp / (d * 1e-6) / 1e9)
        best = {kind: sorted(x)[int(len(x) * 0.9)] for kind, x in bw.items() if len(x) >= 20}
        if best:
            add("interconnect class between the tensor-parallel ranks", "yes", ", ".join(f"{k} {x:.0f} GB/s (90th percentile)" for k, x in best.items()), "bytes moved / duration of the fastest collectives (the fastest ones do not wait); ~300+ GB/s means NVLink, ~10-50 GB/s means a couple of 100G NICs", "inferred")
    add("number of training steps / total run length", "no", None, "one traced step carries no step count", "not exposed")
    add("retraining cadence", "no", None, "needs a schedule; one trace has none (the capture time is the only timestamp)", "not exposed")
    add("weights, data, loss design, features, learning-rate schedule", "no", None, "a trace holds none of these", "not exposed")
    if not (v(L, "moe") or (f.get("ffn") or {}).get("value")):
        add("feed-forward width, number of attention heads, key/value heads", "no, unless a catalog model matches", None, "collectives do not depend on them", "not exposed")
    return rows


def render(rows):
    w = max(len(r["item"]) for r in rows)
    out = []
    for r in rows:
        val = "" if r["value"] is None else f"  {r['value']}"
        out.append(f"{r['item']:<{w}}  {r['exposed']:<22} [{r['tier']}]{val}")
        if r["how"]:
            out.append(" " * (w + 2) + "how: " + r["how"])
    return "\n".join(out)
