"""Scalar arguments recorded in operator inputs: hyperparameters a trace can give away.

A PyTorch-derived trace stores every scalar argument of every operator it records. Which hyperparameters that exposes depends on how the
job calls them: a torch-native `AdamW(fused=True)` passes learning rate, betas, weight decay and eps as arguments of `aten::_fused_adamw_`;
a foreach AdamW leaves the decay factor and the bias correction (which gives the Adam step index early in training); a loss with label
smoothing passes it to `aten::cross_entropy_loss`; dropout probability is an argument too. The gradient-clipping threshold is NOT recorded
(tested with torch's clip_grad_norm_: the clamp's max is always 1.0 and max_norm appears nowhere).
An optimizer called from a C++/CUDA extension (Apex or Megatron fused Adam, as in the three real traces we hold) records none of them.
Floats are stored with six decimals, so epsilons like 1e-8 are lost.

`WATCH` names what to collect while reading a file; `derive` is pure arithmetic on the collected text records.
"""
import ast, math, re

WATCH = re.compile(r"^(aten::dropout|aten::native_dropout|aten::cross_entropy_loss|aten::clamp|aten::_fused_adam\w*_|aten::_foreach_div_|aten::_foreach_mul_|aten::_foreach_add_|"
                   r"_VocabParallelCrossEntropy|_RMSNorm|aten::layer_norm|aten::native_layer_norm|FusedAttnFunc|aten::pow)$")
CAP = 60


def _vals(text):
    try:
        v = ast.literal_eval(text)
    except Exception:
        try:
            v = ast.literal_eval(re.sub(r"<(None|Object)>", "None", text))
        except Exception:
            return None
    return v if isinstance(v, list) else None


def _floats(v):
    return [x for x in v if isinstance(x, float)]


def derive(records):
    """records: {op name: [values text, ...]}. Returns {item: {value, how, tier}} for what the scalars fix; absent when not recorded."""
    R = {}
    put = lambda k, v, how, tier="read": R.__setitem__(k, {"value": v, "how": how, "tier": tier})
    ps = set()
    for n in ("aten::dropout", "aten::native_dropout"):
        for t in records.get(n, []):
            v = _vals(t)
            if v and len(v) >= 2 and isinstance(v[1], float):
                ps.add(v[1])
    if ps:
        put("dropout_probability", sorted(ps), "second argument of aten::dropout")
    ls = set()
    for t in records.get("aten::cross_entropy_loss", []):
        v = _vals(t)
        if v and len(v) >= 6 and isinstance(v[5], float):
            ls.add(v[5])
    for t in records.get("_VocabParallelCrossEntropy", []):
        v = _vals(t)
        if v and len(v) >= 3 and isinstance(v[2], float):
            ls.add(v[2])
    if ls:
        put("label_smoothing", sorted(ls), "label-smoothing argument of the loss")
    eps = set()
    for t in records.get("_RMSNorm", []):
        v = _vals(t)
        if v and len(v) >= 3 and isinstance(v[2], float):
            eps.add(v[2])
    for n in ("aten::layer_norm", "aten::native_layer_norm"):
        for t in records.get(n, []):
            v = _vals(t)
            if v:
                f = _floats(v)
                if f:
                    eps.add(f[0])
    if eps:
        put("norm_epsilon", sorted(eps), "epsilon argument of the normalisation op")
    for t in records.get("FusedAttnFunc", []):
        v = _vals(t)
        if v:
            f = [x for x in v if isinstance(x, float)]
            if len(f) >= 2:
                put("attention_softmax_scale", f[0], "scale argument of the fused attention op (1/sqrt(head size) is the standard value)")
                put("attention_dropout", f[1], "dropout argument of the fused attention op")
                if True in v:
                    put("attention_causal_mask", True, "mask flag of the fused attention op", "inferred")
                break
    # torch-native Adam / AdamW
    fused = []
    for n, tl in records.items():
        if n.startswith("aten::_fused_adam"):
            for t in tl:
                v = _vals(t)
                if v:
                    f = _floats(v)
                    if len(f) >= 4:
                        fused.append(f[:5])
    if fused:
        put("optimizer_learning_rate_by_step", [round(f[0], 9) for f in fused], "first scalar argument of aten::_fused_adam(w)_, one call per optimizer step in the file: the learning-rate schedule over the traced steps")
        put("optimizer_betas", [fused[0][1], fused[0][2]], "second and third scalar arguments of aten::_fused_adam(w)_")
        put("optimizer_weight_decay", fused[0][3], "fourth scalar argument")
    else:
        bcs, betas = [], set()
        for t in records.get("aten::_foreach_div_", []):
            v = _vals(t)
            if v and len(v) == 2 and isinstance(v[1], list) and v[1] and all(isinstance(x, float) for x in v[1]):
                bcs.append(v[1][0])
        for t in records.get("aten::_foreach_mul_", []):
            v = _vals(t)
            if v and len(v) == 2 and isinstance(v[1], float) and 0.9 <= v[1] < 1.0:
                betas.add(v[1])
        if bcs and betas:
            for b in sorted(betas):
                steps = []
                for c in bcs:
                    t = next((t for t in range(1, 5000) if abs(math.sqrt(1 - b ** t) - c) < 5e-6), None)
                    steps.append(t)
                if all(s is not None for s in steps):
                    put("optimizer_step_index", steps, f"bias-correction scalar sqrt(1 - beta2^t) with beta2 = {b}: the Adam step count t, readable only while beta2^t is still visibly below 1", "derived")
                    put("optimizer_betas", [None, b], "a scalar multiplier equal to beta2 on the second-moment state", "inferred")
                    break
    return R


def collect_from_pytorch_json(path):
    """The same records from a PyTorch execution-trace JSON file (the format `ExecutionTraceObserver` writes)."""
    import json
    d = json.load(open(path))
    out = {}
    for n in d.get("nodes", []):
        if WATCH.match(n.get("name", "")) or n.get("name", "").startswith("aten::_fused_adam"):
            vals = (n.get("inputs") or {}).get("values")
            if isinstance(vals, list):
                out.setdefault(n["name"], []).append(repr(vals))
    return out
