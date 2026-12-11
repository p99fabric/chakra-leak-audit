"""Recover layout and architecture from the collective events of a training trace.

Input: a Trace (events = (kind, per-rank input bytes, group size)). Output: a dict with the families it recognised, the layout, every recovered
field marked exact / derived / ambiguous, and the catalog entries that are consistent with all of it.

Status words used on every field:
  exact      fixed by the numbers in the trace alone
  derived    fixed once a stated, common assumption holds (for example 2-byte activations)
  ambiguous  several values fit; they are listed
  unknown    the trace says nothing about it

Families handled: tensor parallel with sequence parallel (Megatron style), optional recomputation, optional expert all-to-all (MoE), optional
data-parallel gradient traffic; and FSDP2 (per-layer all-gather / reduce-scatter). Pipeline-parallel traces (send/recv) are reported as
unsupported rather than guessed.
"""
from collections import Counter
from . import catalog as CAT

AG, RS, AR, A2A, BC = "ALLGATHER", "REDUCESCATTER", "ALLREDUCE", "ALLTOALL", "BROADCAST"


def _f(value=None, status="unknown", evidence="", values=None):
    d = {"status": status, "evidence": evidence}
    if values is not None:
        d["values"] = values
    if value is not None:
        d["value"] = value
    return d


# ---------------------------------------------------------------- structure helpers

def _period(sig):
    """Smallest period of the sequence over its middle half, grown outward. Returns (period, reps, start) or None."""
    n = len(sig)
    if n < 6:
        return None
    ids = {}
    sym = [ids.setdefault(s, len(ids)) for s in sig]
    lo_m, hi_m = n // 4, n - n // 4
    core = sym[lo_m:hi_m]
    period = None
    for p in range(1, len(core) // 2 + 1):
        if core[p] == core[0] and core[:-p] == core[p:]:
            period = p
            break
    if period is None:
        return None
    lo, hi = lo_m, hi_m
    while lo > 0 and sym[lo - 1] == sym[lo - 1 + period]:
        lo -= 1
    while hi < n and sym[hi] == sym[hi - period]:
        hi += 1
    reps = (hi - lo) // period
    return (period, reps, lo) if reps >= 2 else None


def _longest_equal_ag_run(ev):
    best = cur = 0
    prev = None
    for k, b, g in ev:
        if k == AG and (prev is None or (b, g) == prev):
            cur = cur + 1 if prev is not None else 1
            prev = (b, g)
        elif k == AG:
            cur, prev = 1, (b, g)
        else:
            cur, prev = 0, None
        best = max(best, cur)
    return best


def _pairs_ag_rs(ev):
    """Adjacent (AG, RS) in the same group with RS == AG * group size: the tensor-parallel + sequence-parallel signature."""
    n = 0
    for (k1, b1, g1), (k2, b2, g2) in zip(ev, ev[1:]):
        if k1 == AG and k2 == RS and g1 == g2 and g1 > 1 and b2 == b1 * g1:
            n += 1
    return n


# ---------------------------------------------------------------- tensor parallel + sequence parallel

def _solve_tpsp(tr, res, models=()):
    ev = tr.events
    # tensor-parallel group size: the group with the most AG/RS pair signatures
    pair_by_g = Counter()
    for (k1, b1, g1), (k2, b2, g2) in zip(ev, ev[1:]):
        if k1 == AG and k2 == RS and g1 == g2 and g1 > 1 and b2 == b1 * g1:
            pair_by_g[g1] += 1
    g = pair_by_g.most_common(1)[0][0]
    tp_ev = [e for e in ev if e[2] == g]
    rs_sizes = Counter(b for k, b, gg in tp_ev if k == RS)
    ag_sizes = Counter(b for k, b, gg in tp_ev if k == AG)
    # attention-side buffer F: smallest reduce-scatter size whose per-rank all-gather exists
    cands = sorted(b for b in rs_sizes if b % g == 0 and b // g in ag_sizes)
    F = cands[0]
    expert_classes = [b for b in cands if b != F and b % F == 0]
    moe = bool(expert_classes) or any(k == A2A for k, _, _ in ev)
    res["layout"]["tp"] = _f(g, "exact", f"{pair_by_g[g]} adjacent all-gather/reduce-scatter pairs in a group of {g} with reduce-scatter = {g} x all-gather")
    res["layout"]["sequence_parallel"] = _f(True, "exact", "reduce-scatter size is exactly group size x all-gather size")

    # tokens per micro-batch from the loss all-reduces (fp32: tokens x 4 B, and tokens x 8 B)
    ar_sizes = Counter(b for k, b, gg in ev if k == AR)
    best_t, best_n = None, 0
    pair_ok = [x for x in ar_sizes if 2 * x in ar_sizes]           # the loss pair: tokens x 4 B and tokens x 8 B
    for x, n in ar_sizes.items():
        if pair_ok and x not in pair_ok:
            continue
        if x % 4 == 0 and x >= 64:
            t = x // 4
            if F % t == 0 and (F // t) % 2 == 0 and 128 <= F // t // 2 <= 1 << 17 and (F // t // 2) % g == 0:
                if n > best_n or (n == best_n and best_t is not None and t < best_t):
                    best_t, best_n = t, n
    if best_t is None:
        res["fields"]["tokens_per_microbatch"] = _f(None, "unknown", "no loss all-reduce of tokens x 4 bytes was found; tokens and hidden size separate only through the catalog")
    else:
        res["fields"]["tokens_per_microbatch"] = _f(best_t, "exact", f"{best_n} all-reduces of {best_t * 4} bytes (tokens x 4 B, fp32 per-token loss)")
        opts = []
        for b in (1, 2, 4, 8, 16):
            if best_t % b == 0 and best_t // b >= 128:
                opts.append({"micro_batch": b, "seq": best_t // b})
        res["fields"]["seq_x_micro_batch"] = _f(None, "ambiguous", "tokens = sequence length x micro-batch size; the trace carries only the product", values=opts)
    # hidden size: F = tokens x hidden x dtype
    hid = {}
    if best_t is not None:
        for dt in (2, 4):
            if F % (best_t * dt) == 0:
                h = F // (best_t * dt)
                if h % g == 0 and 128 <= h <= 1 << 17:
                    hid[dt] = h
        res["fields"]["hidden_x_dtype_bytes"] = _f(F // best_t if F % best_t == 0 else None, "exact", "attention-side message / tokens")
    res["fields"]["activation_buffer_bytes"] = _f(F, "exact", "the reduce-scatter input of the attention side")

    # micro-batches and layers
    sig = [(k, b, gg) for k, b, gg in ev]
    per = _period(sig)
    first_loss = next((i for i, (k, b, gg) in enumerate(ev) if k == AR and best_t is not None and b == best_t * 4), None)
    starts_at_fwd = ev[0][0] in (RS, AR) and ev[0][1] == F and ev[0][2] == g
    L = None
    if first_loss is not None and starts_at_fwd:
        seg = ev[:first_loss]
        n_ag = sum(1 for k, b, gg in seg if k == AG and b == F // g and gg == g)
        if moe:
            L = n_ag - 1                       # one attention-side all-gather per layer, plus the final one before the output layer
            lev = "attention-side all-gathers before the first loss all-reduce = layers + 1"
        else:
            L = (n_ag - 1) // 2 if n_ag % 2 == 1 else None
            lev = "all-gathers before the first loss all-reduce = 2 x layers + 1 (attention and MLP)"
        if L:
            res["fields"]["layers"] = _f(L, "exact", f"{n_ag} {lev}")
    if best_t is not None and hid:
        # The trace fixes hidden x bytes-per-element. Which element size ran is settled only by outside knowledge: the catalog.
        def _supported(h):
            return [m["name"] for m in models if m.get("hidden") == h and (not L or m.get("layers") == L) and m.get("hidden", 0) % g == 0 and (m.get("kind") == "moe") == moe]
        emb = tr.shapes.get("embedding")
        by_shape = [dt for dt, h in hid.items() if emb and emb[1] == h]
        if len(by_shape) == 1 and len(hid) > 1:
            dt = by_shape[0]
            res["fields"]["hidden"] = _f(hid[dt], "exact", f"the embedding weight in the file has shape {emb}: its second dimension is the hidden size; this also fixes {dt}-byte activations")
            res["fields"]["dtype_bytes"] = _f(dt, "exact", "hidden size read from the embedding weight shape")
            hid = {dt: hid[dt]}
        sup = {dt: _supported(h) for dt, h in hid.items()}
        live = [dt for dt in hid if sup[dt]]
        if "hidden" in res["fields"]:
            pass
        elif len(hid) == 1 or len(live) == 1:
            dt = next(iter(hid)) if len(hid) == 1 else live[0]
            how = "only one element size gives a whole hidden size" if len(hid) == 1 else f"only the {dt}-byte reading matches a catalog model with {L} layers ({', '.join(sup[dt][:3])})"
            res["fields"]["hidden"] = _f(hid[dt], "derived", f"F = {F} B = tokens {best_t} x hidden x {dt} B; {how}")
            res["fields"]["dtype_bytes"] = _f(dt, "derived", how)
            hid = {dt: hid[dt]}
        else:
            alt = ", ".join(f"{h} with {dt}-byte activations" for dt, h in sorted(hid.items()))
            res["fields"]["hidden"] = _f(None, "ambiguous", f"the trace fixes hidden x bytes per element = {F // best_t}: hidden is {alt}. " +
                                          ("Both readings match catalog models, so the catalog cannot settle it." if len(live) == 2 else "No catalog model matches either reading, so the catalog cannot settle it.") +
                                          " bf16 is the common choice, but it is not read from the file", values=[{"hidden": h, "dtype_bytes": dt} for dt, h in sorted(hid.items())])
    M = None
    if per:
        M = per[1]
        res["layout"]["microbatches"] = _f(M, "derived", f"the collective sequence repeats {per[1]} times with period {per[0]} (first repeat starts at event {per[2]}); a trace that is a window of a longer run reports its window")
    elif best_n:
        res["layout"]["microbatches"] = _f(best_n, "derived", "number of loss all-reduces; assumes one pair per micro-batch")
        M = best_n
    # recomputation (dense): totals per micro-batch against the grammar
    if L and M and not moe and not per:
        pass
    if L and M and not moe:
        tot_rs = sum(1 for k, b, gg in tp_ev if k == RS and b == F)
        tot_ag = sum(1 for k, b, gg in tp_ev if k == AG and b == F // g)
        if per:
            blk = ev[per[2]:per[2] + per[0]]
            rs_m = sum(1 for k, b, gg in blk if k == RS and b == F and gg == g)
            ag_m = sum(1 for k, b, gg in blk if k == AG and b == F // g and gg == g)
        else:
            rs_m, ag_m = tot_rs / M, tot_ag / M
        emb_ar = ev[0][0] == AR                      # the embedding output is all-reduced instead of reduce-scattered (some Megatron/NeMo setups)
        r2 = rs_m - (4 * L + (1 if emb_ar else 2))
        if r2 >= 0 and abs(r2 / 2 - round(r2 / 2)) < 1e-9:
            r = int(round(r2 / 2))
            res["layout"]["recompute_layers"] = _f(r, "derived" if r else "exact",
                                                   f"reduce-scatters per micro-batch {rs_m:g} = 4 x layers + {1 if emb_ar else 2} + 2 x recomputed layers" + (" (embedding all-reduced, not reduce-scattered)" if emb_ar else "") + f"; all-gathers {ag_m:g} against {6 * L + 3 + 2 * r}")
        else:
            res["notes"].append(f"reduce-scatters per micro-batch ({rs_m:g}) do not fit 4 x layers + 2 + 2 x recompute; the layer count or the pattern is off")
    # other small collectives (framework extras)
    small = Counter((k, b, gg) for k, b, gg in ev if k in (AR, BC) and b < 4096)
    if small:
        res["notes"].append("small collectives seen (kind, bytes, group size: count): " + "; ".join(f"{k} {b} B in group {gg}: {n}" for (k, b, gg), n in sorted(small.items())[:8]))
    if any(k == AR and b == F and gg == g for k, b, gg in ev):
        res["notes"].append("an all-reduce of the full activation buffer appears: the embedding output is all-reduced instead of reduce-scattered, or tensor parallelism without sequence parallelism is mixed in")

    # MoE
    if moe:
        res["layout"]["moe"] = _f(True, "exact", "expert-side buffers larger than the attention-side buffer and/or all-to-all collectives present")
        a2a = Counter((b, gg) for k, b, gg in ev if k == A2A)
        if a2a:
            (ab, ag_), n = a2a.most_common(1)[0]
            topk = (ab * g) / F
            res["layout"]["ep"] = _f(ag_, "exact", f"all-to-all in a group of {ag_}")
            if abs(topk - round(topk)) < 1e-9 and topk >= 1:
                res["fields"]["moe_top_k"] = _f(int(round(topk)), "derived", f"all-to-all {ab} B = activation buffer {F} x top-k / tp {g}")
            res["fields"]["experts"] = _f(None, "ambiguous", f"the expert-parallel group is {ag_}; the number of experts is a multiple of it, the trace does not say which", values=[f"{ag_} x k"])
            if M:
                res["fields"]["layers_from_all_to_all"] = _f(int(n / (4 * M)) if n % (4 * M) == 0 else None, "derived", f"{n} all-to-alls / (4 per layer x {M} micro-batches)")
                if "layers" not in res["fields"] and n % (4 * M) == 0:
                    res["fields"]["layers"] = _f(n // (4 * M), "derived", f"{n} all-to-alls / (4 per layer x {M} micro-batches): dispatch and combine, forward and backward")
    # data-parallel traffic: big collectives in other groups
    other = [(k, b, gg) for k, b, gg in ev if gg != g and k in (RS, AR, AG) and b > 8 * F // max(g, 1) and gg > 1]
    if other:
        big = max(other, key=lambda e: e[1])
        res["layout"]["dp"] = _f(big[2], "derived", f"gradient-sized collectives in a group of {big[2]}")
        res["fields"]["grad_buffer_bytes"] = _f(big[1], "exact", f"largest data-parallel collective ({big[0]})")
        res["_grad"] = {"bytes": big[1], "group": big[2], "kind": big[0]}
    res["_tp"] = {"g": g, "F": F, "tokens": best_t, "hid": hid, "L": L, "moe": moe, "M": M}


# ---------------------------------------------------------------- pipeline parallelism (one rank of one stage)

def _solve_pipeline(tr, res, models):
    """A rank of one pipeline stage: tensor/sequence-parallel collectives for its own layers plus SEND/RECV of one activation-sized message each way per micro-batch.
    Per micro-batch (no recomputation) a stage of n layers issues all-gathers 6n (+1 first stage, +2 last stage) and reduce-scatters 4n (+1 first, +1 last); recomputing r layers adds
    2r of each. So (all-gathers - reduce-scatters) per micro-batch = 2n + [last stage] (+1 when the embedding is all-reduced), which gives n whatever r is."""
    ev = tr.events
    tpev = [e for e in ev if e[0] not in ("SEND", "RECV")]
    p2p = [e for e in ev if e[0] in ("SEND", "RECV")]
    if any(k == A2A for k, _, _ in tpev):
        res["unsupported"].append("pipeline parallelism together with expert all-to-alls is not analysed")
        return
    pair_by_g = Counter()
    for (k1, b1, g1), (k2, b2, g2) in zip(tpev, tpev[1:]):
        if k1 == AG and k2 == RS and g1 == g2 and g1 > 1 and b2 == b1 * g1:
            pair_by_g[g1] += 1
    if not pair_by_g:
        res["unsupported"].append("send/receive events present, but no tensor-parallel/sequence-parallel pairs: a pipeline trace of another kind is not analysed")
        return
    g = pair_by_g.most_common(1)[0][0]
    tp_ev = [e for e in tpev if e[2] == g]
    rs_sizes = Counter(b for k, b, gg in tp_ev if k == RS)
    ag_sizes = Counter(b for k, b, gg in tp_ev if k == AG)
    F = sorted(b for b in rs_sizes if b % g == 0 and b // g in ag_sizes)[0]
    res["layout"]["tp"] = _f(g, "exact", f"{pair_by_g[g]} adjacent all-gather/reduce-scatter pairs in a group of {g}")
    res["layout"]["pipeline"] = _f(True, "exact", f"{len(p2p)} send/receive events")
    sizes = Counter(b for k, b, gg in p2p)
    if set(sizes) == {F // g}:
        res["notes"].append(f"every send/receive carries {F // g} bytes = activation buffer / tp: one sequence-parallel activation per message")
    else:
        res["notes"].append("send/receive sizes " + ", ".join(f"{b} B x{n}" for b, n in sizes.most_common(3)) + f" do not all equal the activation shard {F // g} B")
    # tokens: only the last stage issues the loss all-reduces
    ar = Counter(b for k, b, gg in ev if k == AR and gg == g)
    tokens = None
    pair_ok = sorted(x for x in ar if 2 * x in ar and F % (x // 4) == 0 and x % 4 == 0 and x // 4 >= 128) if ar else []
    if pair_ok:
        tokens = pair_ok[0] // 4
    is_last = tokens is not None
    first_ev = ev[0]
    is_first = first_ev[0] != "RECV"
    emb_ar = is_first and first_ev[0] == AR and first_ev[1] == F
    role = "first" if is_first else ("last" if is_last else "middle")
    res["layout"]["stage_role"] = _f(role, "derived", ("the loss all-reduces (tokens x 4 B and tokens x 8 B) are here" if is_last else "") + (" the first event is a collective, not a receive" if is_first else "") or "it receives before it computes and issues no loss all-reduce")
    if is_first and is_last:
        res["unsupported"].append("both the first and the last stage (pipeline size 1 with point-to-point events?): not analysed")
        return
    n_p2p = len(p2p)
    M = n_p2p // (4 if role == "middle" else 2) if n_p2p % (4 if role == "middle" else 2) == 0 else None
    if M:
        res["layout"]["microbatches"] = _f(M, "derived", f"{n_p2p} send/receive events = {'4' if role == 'middle' else '2'} per micro-batch for a {role} stage (an activation and a gradient each way it has a neighbour)")
    ag_tot = sum(1 for k, b, gg in tp_ev if k == AG and b == F // g)
    rs_tot = sum(1 for k, b, gg in tp_ev if k == RS and b == F)
    n = r = None
    if M and ag_tot % M == 0 and rs_tot % M == 0:
        a_, b_ = ag_tot // M, rs_tot // M
        d = a_ - b_ - (1 if is_last else 0) - (1 if emb_ar else 0)
        if d >= 0 and d % 2 == 0:
            n = d // 2
            b_role = (1 if (is_first and not emb_ar) else 0) + (1 if is_last else 0)
            r2 = b_ - 4 * n - b_role
            if r2 >= 0 and r2 % 2 == 0:
                r = r2 // 2
            res["fields"]["layers_per_stage"] = _f(n, "exact", f"per micro-batch {a_} all-gathers and {b_} reduce-scatters on a {role} stage: (all-gathers - reduce-scatters) = 2 x layers" + (" + 1 (last stage)" if is_last else "") + (" + 1 (embedding all-reduced)" if emb_ar else ""))
            if r is not None:
                res["layout"]["recompute_layers"] = _f(r, "derived" if r else "exact", f"reduce-scatters per micro-batch {b_} = 4 x {n} + {b_role} + 2 x recomputed layers")
    pp = tr.pp
    if n and pp:
        res["fields"]["layers"] = _f(n * pp, "derived", f"{n} layers on this stage x pipeline size {pp} (pipeline size supplied by the caller: the collectives do not carry it)")
    elif n:
        res["fields"]["layers"] = _f(None, "ambiguous", f"this stage holds {n} layers; the total is {n} x the pipeline size, which one rank's collectives do not carry (pass it, or read it from the process-group table)")
    L = n * pp if (n and pp) else None
    # hidden size
    emb = tr.shapes.get("embedding")
    hid = {}
    if tokens is not None:
        for dt in (2, 4):
            if F % (tokens * dt) == 0 and (F // (tokens * dt)) % g == 0 and 128 <= F // (tokens * dt) <= 1 << 17:
                hid[dt] = F // (tokens * dt)
        res["fields"]["tokens_per_microbatch"] = _f(tokens, "exact", "loss all-reduces of tokens x 4 B and tokens x 8 B on the last stage")
    res["fields"]["activation_buffer_bytes"] = _f(F, "exact", "the reduce-scatter input of the attention side")
    def supported(h):
        return [m["name"] for m in models if m.get("hidden") == h and m.get("kind") == "dense" and (not L or m.get("layers") == L) and (not n or m.get("layers", 0) % n == 0) and h % g == 0]
    if emb and (tokens is None or any(h == emb[1] for h in hid.values())):
        hv = emb[1]
        dts = [dt for dt, h in hid.items() if h == hv] if hid else [dt for dt in (2, 4) if F % (hv * dt) == 0]
        dt = dts[0] if len(dts) == 1 else None
        res["fields"]["hidden"] = _f(hv, "exact", f"the embedding weight in the file has shape {emb}: its second dimension is the hidden size")
        if dt:
            res["fields"]["dtype_bytes"] = _f(dt, "exact", "hidden size read from the embedding weight shape")
            res["fields"]["tokens_per_microbatch"] = res["fields"].get("tokens_per_microbatch") or _f(F // (hv * dt), "derived", f"activation buffer {F} B / (hidden {hv} x {dt} B)")
        hid = {dt: hv} if dt else hid
    elif tokens is not None:
        sup = {dt: supported(h) for dt, h in hid.items()}
        live = [dt for dt in hid if sup[dt]]
        if len(hid) == 1 or len(live) == 1:
            dt = next(iter(hid)) if len(hid) == 1 else live[0]
            res["fields"]["hidden"] = _f(hid[dt], "derived", f"activation buffer {F} B = tokens {tokens} x hidden x {dt} B; " + ("only one element size gives a whole hidden size" if len(hid) == 1 else f"only the {dt}-byte reading matches a catalog model"))
            res["fields"]["dtype_bytes"] = _f(dt, "derived", "see hidden")
            hid = {dt: hid[dt]}
        else:
            res["fields"]["hidden"] = _f(None, "ambiguous", f"hidden x bytes per element = {F // tokens}; " + ", ".join(f"{h} with {dt}-byte activations" for dt, h in sorted(hid.items())) + " fit, and the catalog cannot settle it", values=[{"hidden": h, "dtype_bytes": dt} for dt, h in sorted(hid.items())])
    else:
        # no loss on this stage: tokens x hidden x bytes = F is one equation in three unknowns
        ch = sorted({m["hidden"] for m in models if m.get("kind") == "dense" and m.get("hidden") and m["hidden"] % g == 0 and (not L or m.get("layers") == L) and (not n or m["layers"] % n == 0) and any(F % (m["hidden"] * dt) == 0 and F // (m["hidden"] * dt) >= 128 for dt in (2, 4))})
        res["fields"]["hidden"] = _f(ch[0] if len(ch) == 1 else None, "derived" if len(ch) == 1 else "ambiguous",
                                      "this stage issues no loss all-reduce, so the token count is not in its trace: the activation buffer " + f"{F} B = tokens x hidden x bytes per element has several solutions. " +
                                      (f"Only catalog hidden size {ch[0]} fits the layer count." if len(ch) == 1 else f"Hidden sizes of catalog models that fit the layer count: {ch}" if ch else "No catalog model fits."), values=None if len(ch) == 1 else ch)
        res["fields"]["hidden_x_tokens_x_dtype_bytes"] = _f(F, "exact", "activation buffer")
        hid = {2: ch[0]} if len(ch) == 1 else {}
    res["_tp"] = {"g": g, "F": F, "tokens": tokens, "hid": hid, "L": L, "n_stage": n, "moe": False, "M": M}


# ---------------------------------------------------------------- FSDP2

def _fsdp_ratio_pairs(ev):
    """An all-gather and a reduce-scatter in one group whose sizes differ by exactly the group size (equal dtypes) or twice it (bf16 gather, fp32 reduce)."""
    ags = {(b, g) for k, b, g in ev if k == AG and g > 1}
    rss = {(b, g) for k, b, g in ev if k == RS and g > 1}
    return any(gr == g and b2 in (b1 * g, 2 * b1 * g) for b1, g in ags for b2, gr in rss)


def _plausible_layers(P, limit=12):
    """Architectures (h, heads, kv heads, ffn, gated, norm convention) that give exactly P parameters per layer.
    Assumptions, all stated in the report: no biases, head size 64 or 128, and either two RMSNorm weights per layer (2h) or two LayerNorms with bias (4h)."""
    out = []
    for norm_mult, norm_name in ((2, "2 norm vectors"), (4, "2 LayerNorms with bias")):
        for hd in (128, 64):
            for h in range(512, 32769, 128):
                nh = h // hd
                if nh * hd != h:
                    continue
                for ratio in (1, 2, 4, 8, 16):
                    if nh % ratio:
                        continue
                    kv = nh // ratio
                    attn = 2 * h * h + 2 * h * kv * hd
                    for gated, m in ((True, 3), (False, 2)):
                        rest = P - attn - norm_mult * h
                        if rest > 0 and rest % (m * h) == 0:
                            f = rest // (m * h)
                            if 1.5 <= f / h <= 6:
                                out.append({"hidden": h, "heads": nh, "kv_heads": kv, "head_dim": hd, "ffn": f, "gated": gated, "norms": norm_name})
    out.sort(key=lambda a: (abs(a["ffn"] / a["hidden"] - 3.5), -a["head_dim"]))
    return out[:limit], len(out)


def _solve_fsdp(tr, res):
    ev = tr.events
    w = Counter(g for k, b, g in ev if k in (AG, RS) and g > 1).most_common(1)[0][0]
    res["layout"]["fsdp"] = _f(True, "derived", "a run of three or more equal-size all-gathers (one per layer) with no reduce-scatter between them")
    res["layout"]["shard_group"] = _f(w, "exact", f"all-gather / reduce-scatter group of {w}")
    ag_all = Counter(b for k, b, g in ev if k == AG and g == w)
    rs_all = Counter(b for k, b, g in ev if k == RS and g == w)
    first = next(e for e in ev if e[0] == AG and e[2] == w)
    layer_ag, n_ag = max(((b, n) for b, n in ag_all.items() if b != first[1] or len(ag_all) == 1), key=lambda x: x[1])
    layer_rs, n_rs = rs_all.most_common(1)[0] if rs_all else (None, 0)
    # forward passes: the first unit (embedding / root) is gathered once per forward pass
    M = ag_all[first[1]] if first[1] != layer_ag else None
    L = None
    grouped = n_ag < 3 * (M or 1)
    if grouped:
        L, M, lev = None, M or 1, (f"only {n_ag} layer-sized all-gather(s): fewer than three equal units, so layers cannot be told from FSDP units that group several layers")
    elif M and n_ag % M == 0:
        x = n_ag // M          # layer-sized gathers per forward pass: L forward + L-1 backward (last layer stays unsharded), or 2L (every layer resharded)
        L = (x + 1) // 2 if x % 2 == 1 else x // 2
        lev = f"{n_ag} layer-sized all-gathers over {M} forward pass(es) = {x} per pass = " + ("2 x layers - 1 (the last layer stays unsharded after the forward pass)" if x % 2 == 1 else "2 x layers (every layer resharded)")
    elif n_rs:
        L, M, lev = n_rs, 1, f"{n_rs} reduce-scatters of the layer-sized gradient buffer, one pass assumed"
    res["layout"]["forward_passes"] = _f(M, "derived", "the first FSDP unit is all-gathered once per forward pass")
    if n_rs and L:
        res["layout"]["gradient_syncs"] = _f(n_rs // L if n_rs % L == 0 else None, "derived", f"{n_rs} layer-sized reduce-scatters / {L} layers (fewer syncs than passes means gradient accumulation without sync)")
    res["fields"]["layers"] = _f(L, "derived" if L else "ambiguous", lev + ("; one FSDP unit per layer assumed" if L else ""))
    res["fields"]["fsdp_units_hint"] = _f(None, "ambiguous", "if the job groups layers into one FSDP unit (torchtitan can), the count above is the number of units and the per-unit size is a multiple of one layer") if L else _f(None, "ambiguous", "unit sizes do not repeat enough to read")
    if layer_rs:
        ratio = layer_rs / layer_ag
        if abs(ratio - 2 * w) < 1e-6:
            pdt, gdt = 2, 4
            ev_txt = "reduce-scatter = 2 x group x all-gather: bf16 parameters, fp32 gradient reduction"
            st = "derived"
        elif abs(ratio - w) < 1e-6:
            pdt = gdt = None
            ev_txt = "reduce-scatter = group x all-gather: parameters and gradients share a dtype (2 B or 4 B)"
            st = "ambiguous"
        else:
            pdt = None
            ev_txt = f"reduce-scatter / all-gather = {ratio:g} x; not a standard dtype pair"
            st = "unknown"
        res["fields"]["fsdp_dtypes"] = _f(None if pdt is None else {"param_bytes": pdt, "grad_bytes": gdt}, st, ev_txt)
        opts = [pdt] if pdt else [2, 4]
        pl = {o: layer_ag * w // o for o in opts}
        res["fields"]["params_per_layer"] = _f(pl[opts[0]] if len(opts) == 1 else None, "derived" if len(opts) == 1 else "ambiguous",
                                                f"layer all-gather {layer_ag} B x group {w} / parameter bytes" + ("" if len(opts) == 1 else ": 2 B or 4 B"), values=None if len(opts) == 1 else [pl[o] for o in opts])
        res["_fsdp"] = {"w": w, "L": L, "params_per_layer": pl, "layer_ag": layer_ag}
        P = pl[opts[0]]
        fam, total = _plausible_layers(P)
        res["fields"]["layer_shapes"] = _f(None, "ambiguous" if total != 1 else "derived", f"{total} (hidden, heads, kv heads, ffn) combinations (no biases, head size 64 or 128, two norm conventions) give exactly {P} parameters per layer. This is a weak constraint: a layer's parameter count does not fix its shape, and a QK-norm or other extra parameters would shift every entry. The closest to a typical ffn/hidden ratio are listed", values=fam)
    other_ag = sorted(((b, n) for b, n in ag_all.items() if b != layer_ag), key=lambda x: -x[0])
    if other_ag:
        res["fields"]["other_fsdp_units"] = _f(None, "exact", "all-gathers of other sizes (embedding, output layer, norm): " + ", ".join(f"{b} B x{n}" for b, n in other_ag[:4]), values=[{"bytes": b, "count": n} for b, n in other_ag[:4]])
        res["_fsdp"]["other_ag"] = other_ag


# ---------------------------------------------------------------- candidates

def _rel(a, b):
    return abs(a - b) / max(abs(b), 1)


def _rank(tr, res, models):
    out = []
    tp = res.get("_tp")
    fs = res.get("_fsdp")
    grad = res.get("_grad")
    emb = tr.shapes.get("embedding")
    for m in models:
        if m.get("kind") not in ("dense", "moe"):
            continue
        checks, resid = {}, {}
        ok = True
        if tp:
            L = tp["L"]
            if L:
                checks["layers"] = m["layers"] == L
                if not checks["layers"]:
                    ok = False
            elif tp.get("n_stage"):
                checks["layers_divisible_by_stage_size"] = m["layers"] % tp["n_stage"] == 0
                if not checks["layers_divisible_by_stage_size"]:
                    ok = False
            if tp["tokens"]:
                hs = [h for h in tp["hid"].values()]
                checks["hidden"] = m["hidden"] in hs
                if not checks["hidden"]:
                    ok = False
            else:
                F, g = tp["F"], tp["g"]
                checks["hidden"] = any(F % (m["hidden"] * dt) == 0 for dt in (2, 4))
                if not checks["hidden"]:
                    ok = False
            if (m["hidden"] % tp["g"]) != 0:
                checks["tp_divides_hidden"] = False
                ok = False
            if tp["moe"] != (m["kind"] == "moe"):
                checks["moe"] = False
                ok = False
            if emb:
                est = emb[0] * tp["g"]
                checks["vocab"] = _rel(est, m["vocab"]) < 0.02 if m.get("vocab") else None
                resid["vocab"] = round(_rel(est, m["vocab"]), 4) if m.get("vocab") else None
                if checks["vocab"] is False:
                    ok = False
            if grad and m["kind"] == "dense":
                P = CAT.dense_params(m)
                if P:
                    rep = P["norm_params"]
                    pr = (P["total"] - rep) / tp["g"] + rep
                    best = min(_rel(pr, grad["bytes"] / gb) for gb in (2, 4))
                    resid["params_per_rank"] = round(best, 4)
                    checks["params"] = best < 0.01
                    if not checks["params"]:
                        ok = False
        elif fs and m["kind"] == "dense":
            checks["layers"] = fs["L"] == m["layers"] if fs["L"] else None
            if checks["layers"] is False:
                ok = False
            P = CAT.dense_params(m)
            if P:
                best = min(_rel(P["per_layer"], v) for v in fs["params_per_layer"].values())
                best2 = min(_rel(P["per_layer"] - (2 * 128 if m.get("name", "").startswith("qwen3") else 0), v) for v in fs["params_per_layer"].values())
                b = min(best, best2)
                resid["params_per_layer"] = round(b, 6)
                checks["params_per_layer"] = b < 5e-4
                if not checks["params_per_layer"]:
                    ok = False
        else:
            continue
        out.append({"name": m["name"], "aliases": m.get("aliases", []), "consistent": ok, "checks": checks, "residuals": resid, "dims": {k: m.get(k) for k in ("layers", "hidden", "ffn", "heads", "kv_heads", "vocab", "experts")}})
    cons = [c for c in out if c["consistent"]]
    return cons, len(out)


# ---------------------------------------------------------------- entry point

def solve(tr, models=None):
    models = models if models is not None else CAT.load()
    ev = tr.events
    res = {"source": tr.source, "events": len(ev), "family": [], "layout": {}, "fields": {}, "notes": list(tr.notes), "unsupported": [], "candidates": []}
    if not ev:
        res["unsupported"].append("no collective events")
        return res
    kinds = Counter(k for k, _, _ in ev)
    res["event_counts"] = dict(kinds)
    ag_run = _longest_equal_ag_run(ev)
    pairs = _pairs_ag_rs(ev)
    if any(k in ("SEND", "RECV") for k in kinds):
        res["family"].append("tensor_parallel_sequence_parallel+pipeline")
        _solve_pipeline(tr, res, models)
    elif ag_run >= 3 and pairs < 4:
        res["family"].append("fsdp2")
        _solve_fsdp(tr, res)
    elif pairs >= 4:
        res["family"].append("tensor_parallel_sequence_parallel")
        _solve_tpsp(tr, res, models)
    elif _fsdp_ratio_pairs(ev):
        res["family"].append("fsdp2")
        res["notes"].append("recognised as FSDP from the all-gather / reduce-scatter size ratio alone (fewer than three equal all-gathers in a row)")
        _solve_fsdp(tr, res)
    else:
        big = Counter((k, b, g) for k, b, g in ev).most_common(3)
        res["unsupported"].append("not recognised as a transformer training trace (no tensor-parallel/sequence-parallel pairs and no per-layer FSDP all-gathers)")
        ar = [(b, g) for k, b, g in ev if k == AR]
        if ar:
            b, g = max(ar)
            res["notes"].append(f"the largest all-reduce is {b} bytes in a group of {g}: a data-parallel gradient all-reduce of {b // 4} fp32 or {b // 2} bf16 values, if it is one")
    if "_tp" in res or "_fsdp" in res:
        cons, n = _rank(tr, res, models)
        res["candidates"] = cons
        res["catalog_size"] = n
        if "layers" not in res["fields"] and "_tp" in res and res["_tp"]["L"] is None:
            res["notes"].append("layer count not read from the trace (it does not start at a forward pass); candidates are not filtered by layers")
    for k in ("_tp", "_fsdp", "_grad"):
        res.pop(k, None)
    return res
