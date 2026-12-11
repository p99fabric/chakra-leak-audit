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
                    if not n.startswith("##") and not n.startswith("ProfilerStep#"):
                        names[re.sub(r"\d+", "#", n)[:90]] += 1
                    if n.startswith("ProfilerStep#"):
                        names[n[:40]] += 1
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
    out["process_groups"] = s.get("process_groups") or []
    out["names"] = dict(names)
    out["markers"] = found
    out["distinct_op_names"] = len(names)
    return out


# (pattern in an operator or kernel name, what it says, tier). Counted over the whole file.
FEATURES = [
    (r"_VocabParallelCrossEntropy$", "next-token cross-entropy loss (vocabulary-parallel), computed once per micro-batch", "read"),
    (r"MoEAuxLossAutoScaler$", "a mixture-of-experts auxiliary (load-balancing) loss is part of the objective", "read"),
    (r"^CheckpointFunction$", "activation checkpointing through torch checkpoint: calls per step", "read"),
    (r"native_dropout(_#)?$", "dropout with probability above zero is active (embedding and fused in-block kernels): calls", "read"),
    (r"^aten::clamp$", "gradient-norm clipping (one clamp of the clip coefficient per step)", "inferred"),
    (r"DistAdamWithParamRemainders", "optimizer keeps bf16 parameters plus the fp32 remainder bits instead of separate fp32 master weights (Apex/NeMo distributed fused Adam)", "read"),
    (r"_MultiProcessingDataLoaderIter", "PyTorch multi-process DataLoader: fetches per traced step (one per micro-batch)", "read"),
    (r"^LinearWithGradAccumulationAndAsyncCommunication$", "Megatron-core tensor-parallel linear layers", "read"),
    (r"SequenceParallelRegion$", "sequence parallelism is on", "read"),
    (r"^_AllToAll$", "token dispatch by all-to-all (mixture of experts)", "read"),
    (r"^ProfilerStep#", "which profiler step the trace was taken at", "read"),
    (r"Optimizer\.step#", "optimizer class named in the step", "read"),
]


def features(scan):
    """Software and training-procedure facts that operator names give away, with counts."""
    out = []
    names = scan.get("names", {})
    for pat, label, tier in FEATURES:
        rx = re.compile(pat)
        hits = {n: c for n, c in names.items() if rx.search(n)}
        if hits:
            if pat.startswith("^ProfilerStep"):
                out.append((label, ", ".join(hits), tier))
            elif pat.startswith("Optimizer"):
                out.append((label, ", ".join(n.split("#", 1)[1] for n in hits), tier))
            else:
                out.append((f"{label}" if "calls" not in label and "fetches" not in label else label, sum(hits.values()), tier))
    return out


def _median(x):
    x = sorted(x)
    return x[len(x) // 2] if x else None


def build(res, scan=None, shape=None):
    """The ledger, as a list of rows {item, exposed, value, how, tier}."""
    f, L = res["fields"], res["layout"]
    v = lambda d, k: (d.get(k) or {}).get("value")
    rows = []
    cands = [c["name"] for c in res.get("candidates", [])]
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
        if not shape or "experts" not in shape:
            add("number of experts", "no, only a multiple of the expert-parallel group", v(L, "ep"), "", "not exposed")
    if v(L, "dp"):
        add("data-parallel degree", "yes", v(L, "dp"), "group size of the gradient collectives", "read")
    if v(f, "grad_buffer_bytes"):
        add("non-expert parameters per tensor-parallel rank", "yes", f"{v(f, 'grad_buffer_bytes') // 2:,} (bf16 gradient buffer / 2)", "size of the gradient reduce-scatter", "read")
    if shape:
        S = shape
        g = lambda k: (S.get(k) or {}).get("value")
        for k, label, how in (("attention_heads", "attention heads", ""), ("kv_heads", "key/value heads", ""), ("head_dim", "head size", ""), ("attention_kind", "attention kind", ""),
                              ("ffn_width", "feed-forward width", ""), ("activation", "activation function", ""), ("norm", "normalisation", ""), ("position_embedding", "position encoding", ""),
                              ("sequence_length", "sequence length", ""), ("micro_batch_size", "micro-batch size (sequences)", ""), ("position_table", "context length of learned positions", ""),
                              ("experts", "number of experts", ""), ("experts_per_token", "experts per token", ""), ("vocab_padded", "vocabulary size (padded)", ""), ("tokenizer_family", "tokenizer family", ""),
                              ("gpu_architecture", "GPU architecture", ""), ("torch_compile", "torch.compile in use", ""), ("linear_bias", "bias on the projections", "")):
            if k in S:
                add(label, "yes", S[k]["value"], S[k]["how"], S[k]["tier"])
        if g("parameters_blocks"):
            tot = g("parameters_blocks") + (g("parameters_embedding") or 0)
            fbuf = g("flat_buffer_elements")
            add("parameter count", "yes (about 10%; see the buffer check)", f"{tot / 1e9:.1f} billion with one embedding table; {(tot + (g('parameters_embedding') or 0)) / 1e9:.1f} billion if the output layer is untied", S["parameters_blocks"]["how"], "derived")
        if g("flat_buffer_elements") and (tp or 1) and not g("experts"):
            fe = g("flat_buffer_elements")
            tot_bl = g("parameters_blocks") + 2 * (g("parameters_embedding") or 0)
            add("check: the file's own largest flat buffer", "yes", f"{fe:,} elements per rank (x {tp} = {fe * tp / 1e9:.1f} billion) against {g('parameters_blocks') / 1e9:.1f}-{tot_bl / 1e9:.1f} billion derived from the shapes",
                "the job zeroes one flat buffer per step; for a mixture of experts it is split per expert group. Where it exceeds the shape count (padding or extra parameters) the count above is only good to about 10%", "read")
        hp = {k[3:]: v for k, v in S.items() if k.startswith("hp_")}
        names_ = (("dropout_probability", "dropout probability"), ("label_smoothing", "label smoothing"), ("norm_epsilon", "normalisation epsilon"),
                  ("attention_softmax_scale", "attention softmax scale"), ("attention_dropout", "attention dropout"), ("attention_causal_mask", "causal attention mask"),
                  ("optimizer_learning_rate_by_step", "learning rate at each traced step"), ("optimizer_betas", "Adam betas"), ("optimizer_weight_decay", "weight decay"),
                  ("optimizer_step_index", "Adam step index (training step count)"))
        for k, lab in names_:
            if k in hp:
                add(lab, "yes", hp[k]["value"], hp[k]["how"], hp[k]["tier"])
        if not any(k.startswith("optimizer_") for k in hp):
            add("learning rate, betas, weight decay, step index", "no, for this file", None, "the optimizer ran inside a C++/CUDA extension (Apex or Megatron fused Adam), so its scalar arguments are not recorded; a torch-native AdamW would record them (tested on a small PyTorch run)", "not exposed")
        if g("expert_buffer_check"):
            add("check: expert parameters against the file's flat buffer", "yes", f"{g('expert_buffer_check'):,} elements, an exact match", S["expert_buffer_check"]["how"], "read")
        T = (S.get("timing") or {}).get("value")
        if T and T.get("busy_sum_us"):
            bs = T["busy_sum_us"]; tot = sum(bs.values())
            add("where the GPU's kernel time goes", "yes", ", ".join(f"{c} {v / tot * 100:.0f}%" for c, v in sorted(bs.items(), key=lambda kv: -kv[1])) + f" of {tot / 1e6:.1f} s of kernel time", "sum of kernel durations by kernel name (communication kernels include time spent waiting for other ranks; no start times in this file, so overlap between kernels is not known)", "read")
            if "span_us" in T:
                add("communication hidden behind compute", "yes", f"{T['comm_overlapped_with_compute_us'] / max(T['comm_union_us'], 1) * 100:.0f}%", "intersection of kernel intervals", "read")
            else:
                add("whether communication overlaps compute", "no", None, "the file records durations but not start times of kernels", "not exposed")
        if g("parameters_active_blocks"):
            add("parameters used per token (mixture of experts)", "yes", f"{g('parameters_active_blocks') / 1e9:.1f} billion in the blocks", S["parameters_active_blocks"]["how"], "derived")
        if g("flops_per_rank_step"):
            lo, hi = g("flops_per_rank_step")
            sc_ = scan or {}
            comp = max((sc_.get("gpu_stream_us") or {0: 0}).values())
            if comp:
                add("achieved compute rate per GPU", "yes", f"{lo / (comp / 1e6) / 1e12:.0f}-{hi / (comp / 1e6) / 1e12:.0f} TFLOP/s", "exact parameter count x tokens per step over the GPU stream's busy time; causal-half to full attention", "derived")
                arch = g("gpu_architecture") or ""
                peak = 989 if "Hopper" in arch else (312 if "A100" in arch else None)
                if peak:
                    add("share of the GPU's datasheet peak reached", "yes", f"{lo / (comp / 1e6) / 1e12 / peak * 100:.0f}-{hi / (comp / 1e6) / 1e12 / peak * 100:.0f}% of {peak} TFLOP/s (dense bf16)", "a quality-of-training-stack signal: how well tuned the job is", "inferred")
    if shape and cands:
        from . import catalog as _cat
        try:
            byname = {n: m for m in _cat.load() for n in [m["name"]] + m.get("aliases", [])}
        except Exception:
            byname = {}
        diffs = []
        for nm in cands:
            m = byname.get(nm)
            if not m:
                continue
            bad = [f"{lab} {m.get(key)} (published) vs {shape[sk]['value']} (read)" for key, sk, lab in (("kv_heads", "kv_heads", "key/value heads"), ("heads", "attention_heads", "heads"), ("ffn", "ffn_width", "feed-forward width"))
                   if sk in shape and m.get(key) and m.get(key) != shape[sk]["value"]]
            diffs.append(f"{nm}: " + ("; ".join(bad) if bad else "agrees on heads, key/value heads and feed-forward width"))
        if diffs:
            add("does the matching published model agree with the shapes", "yes", diffs, "the operator shapes are the model that ran; a name match from the collectives alone can be wrong", "read")
    # parameter count estimate for dense models from hidden and layers alone
    if h and n_l and not v(L, "moe") and not shape:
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
        pg = [x for x in scan.get("process_groups", []) if isinstance(x, dict)]
        if pg:
            world = max((x.get("group_size") or 0) for x in pg)
            groups = sorted({(x["group_size"], tuple(x["ranks"])) for x in pg if x.get("ranks") and x.get("group_size", 0) > 1 and "gloo" not in x.get("backend_config", "")})
            desc = "; ".join(f"{n} ranks {list(r) if len(r) <= 8 else str(list(r[:4])) + '...'}" for n, r in groups)
            add("number of GPUs in the job", "yes", world, "size of the default process group", "read")
            if groups:
                add("which ranks share each parallel group", "yes", desc, "the process-group table lists this rank's group members; consecutive ranks are the tensor group, a constant stride is data or expert parallel (so which GPUs sit on one node follows from the launcher's rank order)", "read")
            if any("gloo" in x.get("backend_config", "") for x in pg):
                add("CPU (Gloo) groups present", "yes", True, "backend of the process-group table: Gloo groups are used for host-side coordination such as checkpointing", "read")
        meta = scan.get("meta") or {}
        wall = None
        if isinstance(meta.get("start_ts"), int) and isinstance(meta.get("finish_ts"), int) and meta["finish_ts"] > meta["start_ts"]:
            wall = (meta["finish_ts"] - meta["start_ts"]) / 1e3          # read as milliseconds (unit not stated in the file)
        gpu0 = scan["gpu_stream_us"]
        comp0 = max(gpu0.values()) / 1e6 if gpu0 else 0
        dp_world = (max((x.get("group_size") or 0) for x in pg) if pg else None)
        dp_eff = v(L, "dp") or (dp_world // tp if dp_world and tp and dp_world % tp == 0 else None)
        if dp_eff and not v(L, "dp"):
            add("data-parallel degree implied by the world size", "yes", dp_eff, "world size / tensor-parallel size, if no pipeline is used (a pipeline would show as send/receive)", "inferred")
        if dp_eff and tokens and M:
            seq = (shape or {}).get("micro_batch_size", {}).get("value") if shape else None
            add("global batch per optimizer step", "yes", f"{tokens * M * dp_eff:,} tokens" + (f" ({seq * M * dp_eff} sequences)" if seq else ""), "tokens per micro-batch x micro-batches x data-parallel degree", "derived")
        if wall and tokens and M:
            if comp0 and wall < comp0:
                wall = None
        if wall and tokens and M:
            gpus = dp_world or (tp * (dp_eff or 1))
            gtok = tokens * M * (dp_eff or 1)
            tps = gtok / wall
            add("wall-clock of the traced step", "yes", f"{wall:.1f} s", "capture window from the file's metadata, read as milliseconds" + ("; at least the compute kernel time above fits inside it" if comp0 else "; no kernel durations in this file to cross-check the unit") + ". Tracing itself slows a step, so this is an upper bound on the real step time", "inferred")
            add("training throughput of the whole job", "yes", f"{tps:,.0f} tokens/s on {gpus} GPUs ({tps / gpus:,.0f} tokens/s per GPU)", "global batch over the window" + ("" if dp_world else " (GPU count assumed tp x dp: the file has no process-group sizes)"), "inferred")
            add("GPU-hours to train on one trillion tokens at this speed", "yes", f"{gpus * wall / gtok * 1e12 / 3600:,.0f}", "GPUs x step time / global batch; an upper bound if tracing slowed the step", "inferred")
            fl = ((shape or {}).get("flops_per_rank_step") or {}).get("value")
            arch = ((shape or {}).get("gpu_architecture") or {}).get("value") or ""
            if fl and "Hopper" in arch:
                add("end-to-end utilisation including waiting", "yes", f"{fl[0] / wall / 989e12 * 100:.1f}-{fl[1] / wall / 989e12 * 100:.1f}% of an H100's dense bf16 peak", "FLOPs per rank over the whole window; a lower bound if tracing slowed the step", "inferred")
        for label, val, tier in features(scan):
            add(label, "yes", val, "operator and kernel names in the file", tier)
        gpu = scan["gpu_stream_us"]
        comp = max(gpu.values()) if gpu else 0
        evs = scan["events"]
        comm = sum(e.get("dur_us") or 0 for e in evs)
        if comp:
            add("GPU compute time in the traced step", "yes", f"{comp / 1e6:.1f} s", "kernel durations", "read")
        if comm:
            add("time spent in collectives in the traced step", "yes", f"{comm / 1e6:.1f} s", "collective durations (includes waiting for other ranks)", "read")
        # achieved compute rate -> GPU generation
        if comp and h and n_l and tokens and M and tp and not v(L, "moe") and not shape:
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
            top_bw = max(best.values())
            add("does the tensor-parallel group cross the network", "yes", "no, inside one NVLink domain" if top_bw >= 150 else ("yes, over the network" if top_bw <= 60 else "unclear"), "fastest collectives reach " + f"{top_bw:.0f} GB/s: NVLink-class is hundreds of GB/s, a couple of NICs is tens", "inferred")
            add("interconnect class between the tensor-parallel ranks", "yes", ", ".join(f"{k} {x:.0f} GB/s (90th percentile)" for k, x in best.items()), "bytes moved / duration of the fastest collectives (the fastest ones do not wait); ~300+ GB/s means NVLink, ~10-50 GB/s means a couple of 100G NICs", "inferred")
    add("number of training steps / total run length", "no", None, "one traced step carries no step count", "not exposed")
    add("retraining cadence", "no", None, "needs a schedule; one trace has none (the capture time is the only timestamp)", "not exposed")
    add("weights, the data itself, auxiliary-loss coefficient, gradient-clip threshold", "no", None, "tensor contents are never recorded; the coefficient and threshold are Python floats that do not appear as operator arguments (clip threshold tested with torch's clip_grad_norm_)", "not exposed")
    if not shape:
        add("feed-forward width, number of attention heads, key/value heads", "no, unless a catalog model matches", None, "collectives do not depend on them; the operator shapes in the file do (use --exposure on a .et file)", "not exposed")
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
