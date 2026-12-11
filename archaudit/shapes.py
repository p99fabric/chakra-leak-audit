"""Operator input shapes recorded in a Chakra trace, and what they give away.

Besides the collectives, a PyTorch-derived trace records the input shapes of every operator. Those shapes fix the width of every
matrix the model multiplies by, so they expose what the collectives alone cannot: attention heads and key/value heads, head size,
feed-forward width, gated or plain activation, norm type, number of experts and top-k, sequence length vs micro-batch size, vocabulary
and position-table size, GPU architecture, and from them an exact parameter count and a compute rate.
`scan` reads the file; `derive` is pure arithmetic on what `scan` found (so it can be tested without a trace).
"""
import ast, re, collections

_WATCH = re.compile(r"_LayerNormLinear$|^_Linear$|FusedRoPEFunc$|^aten::embedding$|^aten::topk$|^aten::softmax$|FusedAttnFunc$|SwiGLUFunction$|GeLUFunction$|ReLU|"
                    r"fused_mul_silu|fused_gelu|silu|GroupedLinear|rmsnorm|layer_norm|layernorm", re.I)
_CAP = 12


def _shapes(raw):
    try:
        v = ast.literal_eval(raw)
    except Exception:
        return None
    return v if isinstance(v, list) else None


_KERNEL = re.compile(r"^(void |sm\d+|cudnn|triton_|nccl|cutlass|ampere_|volta_|hopper_|std::|at::native|Memcpy|Memset)")
_CATS = (("communication", re.compile(r"^nccl", re.I)), ("attention", re.compile(r"fmha|flash|fused_attn|attn_fwd|attn_bwd|softmax", re.I)),
         ("matrix multiply", re.compile(r"gemm|cutlass|xmma|cublas|gemv|splitk", re.I)), ("normalisation", re.compile(r"rmsnorm|layer_norm|layernorm", re.I)),
         ("rotary / elementwise / optimizer", re.compile(r".")))


def _union(iv):
    iv.sort()
    out, cs, ce = [], None, None
    for a, b in iv:
        if cs is None or a > ce:
            if cs is not None:
                out.append((cs, ce))
            cs, ce = a, b
        elif b > ce:
            ce = b
    if cs is not None:
        out.append((cs, ce))
    return out


def _overlap(a, b):
    i = j = 0
    tot = 0
    while i < len(a) and j < len(b):
        lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if hi > lo:
            tot += hi - lo
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return tot


def scan(path):
    from .vendor import chakra_et as CE
    from . import hyperparams as HP
    hyper = collections.defaultdict(list)
    sh = collections.defaultdict(collections.Counter)
    kinds = collections.Counter()
    arch = collections.Counter()
    names_seen = 0
    ivs = collections.defaultdict(list)
    sums = collections.Counter()
    flat = collections.Counter()
    for msg in CE.read_messages(path):
        nm, inp, st, du = b"", None, None, None
        for f, w, v in CE.fields(msg):
            if f == 2:
                nm = v
            elif f == 8:
                inp = v
            elif f == 6:
                st = v
            elif f == 7:
                du = v
        names_seen += 1
        n = nm.decode(errors="replace")
        if _KERNEL.match(n) and isinstance(du, int) and du > 0:
            for cat, rx in _CATS:
                if rx.search(n):
                    sums[cat] += du
                    if isinstance(st, int):
                        ivs[cat].append((st, st + du))
                    break
        if n in ("aten::zero_", "aten::fill_") and inp is not None:
            for ff, ww, vv in CE.fields(inp):
                if ff == 2:
                    for m in re.finditer(r"\[(\d{8,})\]", vv.decode(errors="replace")):
                        flat[int(m.group(1))] += 1
        m = re.search(r"(?:^|[^a-z])sm(\d{2,3})a?_", n)
        if m:
            arch[m.group(1)] += 1
        if "TorchDynamo" in n:
            kinds["torch_compile"] += 1
        if inp is not None and HP.WATCH.match(n) and len(hyper[n]) < HP.CAP:
            for ff, ww, vv in CE.fields(inp):
                if ff == 1:
                    tx = vv.decode(errors="replace")
                    if tx not in hyper[n]:
                        hyper[n].append(tx)
        if not _WATCH.search(n):
            continue
        key = n[:80]
        kinds[key] += 1
        if inp is not None and len(sh[key]) < _CAP:
            for ff, ww, vv in CE.fields(inp):
                if ff == 2:
                    sh[key][vv.decode(errors="replace")] += 1
    timing = {"busy_sum_us": dict(sums)} if sums else None
    if ivs:
        un = {c: _union(v) for c, v in ivs.items()}
        busy = {c: sum(b - a for a, b in u) for c, u in un.items()}
        comp = _union([x for c, v in ivs.items() if c != "communication" for x in v])
        comm = un.get("communication", [])
        lo = min(a for v in ivs.values() for a, _ in v)
        hi = max(b for v in ivs.values() for _, b in v)
        timing.update({"span_us": hi - lo, "busy_us": busy, "compute_union_us": sum(b - a for a, b in comp), "comm_union_us": sum(b - a for a, b in comm),
                  "comm_overlapped_with_compute_us": _overlap(comp, comm), "gpu_any_busy_us": sum(b - a for a, b in _union(comp + comm))})
    return {"shapes": {k: dict(v) for k, v in sh.items()}, "kinds": dict(kinds), "sm": dict(arch), "nodes": names_seen, "timing": timing, "flat_buffers": dict(flat), "hyper": dict(hyper)}


def _all(scan_, pat):
    out = []
    for k, d in scan_["shapes"].items():
        if re.search(pat, k, re.I):
            for raw, c in d.items():
                s = _shapes(raw)
                if s is not None:
                    out.append((k, s))
    return out


def _dims(x):
    return x if isinstance(x, list) and x and all(isinstance(i, int) for i in x) else None


TOKENIZERS = {"GPT-2 / GPT-3 BPE": 50257, "Llama 1/2 / Mistral 7B/8x7B/8x22B SentencePiece": 32000, "Llama 3 tiktoken-style": 128256,
              "Mistral Tekken / Nemo": 131072, "Qwen 2/2.5": 151646, "Gemma": 256000, "Falcon": 65024, "NeoX / Pythia": 50277}


def vocab_candidates(padded_rows, tp, multiple=128):
    """Tokenizers whose vocabulary, padded to a multiple of `multiple` x tp, equals the embedding's total rows."""
    out = []
    for name, v in TOKENIZERS.items():
        m = multiple * tp
        if -(-v // m) * m == padded_rows:
            out.append((name, v))
    return out


def derive(sc, tp, tokens=None, recompute_layers=0, layers=None, microbatches=None):
    """Architecture facts from the scan. Every item: value, how, tier. Never guesses: an item the shapes do not fix is absent."""
    R = {}
    note = lambda k, v, how, tier="read": R.__setitem__(k, {"value": v, "how": how, "tier": tier})
    # hidden size and norm type, from the fused norm+linear: [x, ln_weight, ln_bias, weight, bias]
    lnl = [s for _, s in _all(sc, r"_LayerNormLinear$")]
    hidden, qkv_rows, up_rows, bias, ln = None, [], [], False, None
    for s in lnl:
        if len(s) >= 4 and _dims(s[1]) and _dims(s[3]) and len(s[3]) == 2 and s[3][1] == s[1][0]:
            hidden = s[1][0]
            up_rows.append(s[3][0])
            ln = "LayerNorm" if _dims(s[2]) else "RMSNorm"
            bias = bias or bool(len(s) > 4 and _dims(s[4]))
    if hidden:
        note("hidden", hidden, "width of the fused norm+linear input")
        note("norm", ln, "the fused norm has a bias vector" if ln == "LayerNorm" else "the fused norm has a weight vector only")
        note("linear_bias", bias, "bias vector present on the projections")
    # attention geometry from rotary / fused attention inputs: [s, b, heads, head_dim] (or [b, s, heads, head_dim])
    heads_local, d, s_len, mb, layout = [], None, None, None, None
    for k, s in _all(sc, r"FusedRoPEFunc$"):
        x = _dims(s[0]) if s else None
        if x and len(x) == 4:
            heads_local.append(x[2]); d = x[3]; s_len, mb = x[0], x[1]; layout = "rope"
    fa = []
    for k, s in _all(sc, r"FusedAttnFunc$"):
        for x in s:
            if _dims(x) and len(x) == 4:
                fa.append(x)
    if fa and not heads_local:
        for x in fa:
            heads_local.append(x[2]); d = x[3]
        s_len, mb = fa[0][0], fa[0][1]
        layout = "attn (assumed [seq, batch, heads, dim] order)"
        if s_len == 1 and mb != 1:
            s_len, mb = mb, s_len
    if heads_local and d and hidden:
        nq = max(heads_local) * tp
        note("head_dim", d, "last dimension of the rotary / attention inputs")
        note("attention_heads", nq, "heads per rank x tensor-parallel size")
        # key/value heads from the fused qkv weight: rows x tp / head_dim = nq + 2 nkv
        nkv = None
        for r in sorted(set(up_rows)):
            tot = r * tp / d
            if tot == int(tot) and (tot - nq) % 2 == 0 and 1 <= (tot - nq) // 2 <= nq and nq % ((tot - nq) // 2) == 0:
                nkv = int((tot - nq) // 2); qkv = r
                break
        if nkv:
            note("kv_heads", nkv, "the fused qkv weight has (heads + 2 x kv heads) x head_dim / tp rows")
            note("attention_kind", "multi-head" if nkv == nq else ("multi-query" if nkv == 1 else "grouped-query"), "heads vs key/value heads")
            up_rows = [r for r in up_rows if r != qkv]
        if s_len:
            note("sequence_length", s_len, "first dimension of the rotary / attention inputs", "read" if layout == "rope" else "derived")
            note("micro_batch_size", mb, "second dimension of the rotary / attention inputs", "read" if layout == "rope" else "derived")
            if tokens and s_len * mb != tokens:
                R["sequence_length"]["conflict"] = f"sequence x batch = {s_len * mb}, the loss all-reduce says {tokens}"
        note("position_embedding", "rotary" if layout == "rope" else "not rotary (learned or none)", "rotary nodes present" if layout == "rope" else "no rotary nodes in the file", "read" if layout == "rope" else "derived")
    # activation and feed-forward width
    act = None
    for k, s in _all(sc, r"silu|SwiGLU|gelu|GeLU|ReLU"):
        x = _dims(s[0]) if s else None
        if not x:
            continue
        a = "gated SwiGLU" if re.search(r"silu|swiglu", k, re.I) else ("GELU" if re.search(r"gelu", k, re.I) else "ReLU")
        cols = x[-1]
        ffn = (cols // 2 if a.startswith("gated") else cols) * tp
        act = (a, ffn, x[0] if len(x) == 2 else None)
        break
    ffn = None
    if act:
        note("activation", act[0], "the activation kernel")
        ffn = act[1]
        note("ffn_width", ffn, "activation input width x tp" + (" / 2 (gate and up)" if act[0].startswith("gated") else ""))
    # experts
    topk = [s for _, s in _all(sc, r"aten::topk$")]
    soft = [s for _, s in _all(sc, r"aten::softmax$")]
    experts, k_used = None, None
    if topk and _dims(topk[0][0]) and len(topk[0][0]) == 2:
        experts = topk[0][0][1]
        note("experts", experts, "second dimension of the router's top-k input")
        small = sorted({s[0][1] for s in soft if _dims(s[0]) and len(s[0]) == 2 and s[0][1] != experts})
        if small:
            k_used = small[0]
            note("experts_per_token", k_used, "the softmax over the selected scores has that width")
    # vocabulary and position table
    emb = []
    for _, s in _all(sc, r"aten::embedding$"):
        x = _dims(s[0]) if s else None
        if x and len(x) == 2:
            emb.append(x)
    if emb and hidden:
        emb = [x for x in emb if x[1] == hidden]
        pos = [x for x in emb if s_len and x[0] == s_len]
        voc = [x for x in emb if x not in pos]
        if pos:
            note("position_table", pos[0][0], "an embedding table with one row per position (learned absolute positions); rows = longest context it can take", "read")
        if voc:
            rows = max(x[0] for x in voc)
            vocab = rows * tp
            note("embedding_rows_per_rank", rows, "vocabulary table's rows on this rank")
            note("vocab_padded", vocab, "embedding rows per rank x tp (a vocabulary-parallel table is split over the tensor-parallel group)", "derived")
            c = vocab_candidates(vocab, tp)
            if c:
                note("tokenizer_family", [n for n, _ in c], "the unpadded vocabulary padded to a multiple of 128 x tp equals this size (a hint: other tokenizers can share it)", "inferred")
    # GPU architecture
    if sc.get("sm"):
        top = max(sc["sm"].items(), key=lambda kv: kv[1])[0]
        gen = {"80": "Ampere (A100)", "86": "Ampere (consumer/RTX class)", "89": "Ada", "90": "Hopper (H100/H200)", "100": "Blackwell (B200)", "120": "Blackwell (consumer)"}.get(top, f"sm{top}")
        note("gpu_architecture", gen, f"kernel names carry sm{top}", "read")
    if sc["kinds"].get("torch_compile"):
        note("torch_compile", True, "TorchDynamo nodes in the file")
    from . import hyperparams as HP
    for k, v in HP.derive(sc.get("hyper") or {}).items():
        R["hp_" + k] = v
    t = sc.get("timing")
    if t:
        R["timing"] = {"value": t, "how": "start time and duration of every GPU kernel in the file", "tier": "read"}
    fb = sc.get("flat_buffers") or {}
    if fb:
        big = max(fb)
        if experts and ffn and hidden and layers:
            exp_buf = layers * (3 if act and act[0].startswith("gated") else 2) * hidden * ffn // tp
            if exp_buf in fb:
                note("expert_buffer_check", exp_buf, "a flat buffer in the file has exactly layers x (3 or 2) x hidden x ffn / tp elements: the expert parameters of one expert group, so experts, ffn width and layers are confirmed", "read")
        note("flat_buffer_elements", big, "the largest flat buffer the job zeroes at the start of a step (the gradient or parameter buffer of one rank)", "read")
    # exact parameter count
    if hidden and R.get("attention_heads") and R.get("kv_heads") and ffn and layers:
        H, nq_, nkv_, d_ = hidden, R["attention_heads"]["value"], R["kv_heads"]["value"], R["head_dim"]["value"]
        attn = H * (nq_ + 2 * nkv_) * d_ + nq_ * d_ * H
        mlp = (3 if act[0].startswith("gated") else 2) * H * ffn
        E = experts or 1
        per_layer = attn + mlp * E + (H * E if experts else 0) + (4 if ln == "LayerNorm" else 2) * H
        P_total = layers * per_layer
        P_active = layers * (attn + mlp * (k_used or 1) + (H * E if experts else 0))
        emb_p = (R["vocab_padded"]["value"] * H) if "vocab_padded" in R else 0
        R["parameters_blocks"] = {"value": P_total, "how": "attention + MLP (x experts) + router + norms, per layer x layers", "tier": "derived"}
        if experts:
            R["parameters_active_blocks"] = {"value": P_active, "how": "same with only the experts each token uses", "tier": "derived"}
        if emb_p:
            R["parameters_embedding"] = {"value": emb_p, "how": "vocabulary rows x hidden (once; twice if the output layer is not tied)", "tier": "derived"}
        # compute per rank per step (matmuls + attention scores), tokens = micro-batch tokens x micro-batches
        T = (tokens or (s_len * mb if s_len and mb else None))
        if T and microbatches and s_len:
            Tt = T * microbatches
            p_mm = P_active + emb_p                      # output layer is a matmul; the input lookup is not
            dense = 6 * p_mm * Tt
            scores = 12 * layers * H * s_len * Tt          # attention scores and weighted sum, full (non-causal) count
            recompute = 2 * (per_layer if not experts else (attn + mlp * (k_used or 1))) * (recompute_layers or 0) * Tt
            lo = (dense + 0.5 * scores + recompute) / tp
            hi = (dense + scores + recompute) / tp
            R["flops_per_rank_step"] = {"value": [lo, hi], "how": "6 x matmul parameters x tokens + attention scores (causal half to full) + recomputed layers, over tp", "tier": "derived"}
    return R
