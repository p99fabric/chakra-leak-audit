#!/usr/bin/env python3
"""Write a small SYNTHETIC Chakra-style .et file with the fields a PyTorch-derived trace carries: operator names, input shapes and scalar arguments,
kernel names with the GPU architecture, start timestamps, capture metadata and the process-group table.

It is made up (a 8-layer grouped-query model at tensor-parallel 4); no real trace is involved. It exists so the scrub profile can be demonstrated and tested
in a repository that must not hold real traces.

  python3 experiments/make_toy_trace.py out.et
"""
import json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from archaudit.scrub import vi, enc

L, H, NQ, NKV, HD, FFN, VOCAB, SEQ, MB, TP, MICRO = 8, 1024, 16, 4, 64, 2816, 32000, 2048, 1, 4, 4
TOK = SEQ * MB
F = TOK * H * 2                                  # one micro-batch's activations in bf16 bytes
VROWS = 8064                                     # 32000 padded to a multiple of 128 x tp, over tp
QKV = (NQ + 2 * NKV) * HD // TP


def f_len(f, b): return enc(f, 2, b)
def f_var(f, v): return enc(f, 0, v)


def attr(name, val):
    return f_len(1, name.encode()) + (f_len(29, val.encode()) if isinstance(val, str) else f_var(9, val))


def node(nid, name, typ, prev, start, dur, attrs, inputs=None):
    m = f_var(1, nid) + f_len(2, name.encode()) + f_var(3, typ)
    if prev:
        m += f_len(4, vi(prev)) + f_len(5, vi(prev))
    m += f_var(6, start) + f_var(7, dur)
    if inputs:
        vals, shapes, types = inputs
        m += f_len(8, f_len(1, vals.encode()) + f_len(2, shapes.encode()) + f_len(3, types.encode()))
    for k, v in attrs.items():
        m += f_len(10, attr(k, v))
    return m


def make(path):
    msgs = []
    meta = f_len(1, b"0.0.4") + b"".join(f_len(2, attr(k, v)) for k, v in
                                          {"schema": "1.0.2-chakra.0.0.4", "pid": 48121, "time": "2026-03-02 11:20:41", "start_ts": 1000000, "finish_ts": 1006000, "rank": 0}.items())
    msgs.append(meta)
    state = {"id": 0, "t": 1000000}

    def add(name, typ, dur, attrs, inputs=None):
        state["id"] += 1
        prev = state["id"] - 1
        state["t"] += 2
        common = {"rf_id": state["id"], "fw_parent": prev, "scope": 2, "tid": 1, "op_schema": "aten::op(Tensor self) -> Tensor"}
        msgs.append(node(state["id"], name, typ, prev, state["t"], dur, {**common, **attrs}, inputs))
        state["t"] += dur

    groups = [{"pg_name": "0", "pg_desc": "default_pg", "backend_config": "cuda:nccl", "ranks": [], "group_size": 16, "group_count": 3},
              {"pg_name": "5", "pg_desc": "tensor-model-parallel group", "backend_config": "cuda:nccl", "ranks": [0, 1, 2, 3], "group_size": 4, "group_count": 3},
              {"pg_name": "6", "pg_desc": "data-parallel group", "backend_config": "cuda:nccl", "ranks": [0, 4, 8, 12], "group_size": 4, "group_count": 3}]
    add("## process_group:init ##", 1, 0, {}, (repr([json.dumps(groups)]), "[[]]", "['String']"))
    cpu, gpu = {"is_cpu_op": 1, "stream": 0}, {"is_cpu_op": 0, "stream": 7}
    add("ProfilerStep#7", 4, 0, cpu)
    add("aten::zero_", 4, 0, cpu, ("[[%d]]" % 22_700_000, "[[22700000]]", "['Tensor(c10::BFloat16)']"))

    def coll(kind_code, size, kname):
        add(kname, 7, (60 + size // (1 << 17)) * 40, {"comm_type": kind_code, "comm_size": size, "pg_name": "5", "stream": 56})

    def layer_ops(i):
        add("_LayerNormLinear", 4, 0, cpu, ("[]", f"[[{SEQ // TP}, {MB}, {H}], [{H}], [], [{QKV}, {H}], [], [0]]", "[]"))
        add("FusedRoPEFunc", 4, 0, cpu, ("[]", f"[[{SEQ}, {MB}, {NQ // TP}, {HD}], [{SEQ}, {MB}, 1, {HD}], []]", "[]"))
        add("sm90_xmma_gemm_bf16bf16_bf16f32_f32_tn_n_tilesize128x256x64_stage3", 4, 12400, gpu)
        add("void fmha_fwd_hopper_bf16_kernel", 4, 7200, gpu)
        add("_LayerNormLinear", 4, 0, cpu, ("[]", f"[[{SEQ // TP}, {MB}, {H}], [{H}], [], [{2 * FFN // TP}, {H}], [], [0]]", "[]"))
        add("SwiGLUFunction", 4, 0, cpu, ("[]", f"[[{TOK}, {2 * FFN // TP}], []]", "[]"))
        add("sm90_xmma_gemm_bf16bf16_bf16f32_f32_tn_n_tilesize128x128x64_stage4", 4, 16800, gpu)

    AG, RS, AR = ("ncclDevKernel_AllGather_RING_LL", "ncclDevKernel_ReduceScatter_Sum_bf16_RING_LL", "ncclDevKernel_AllReduce_Sum_f32_RING_LL")
    for mb in range(MICRO):
        add("aten::embedding", 4, 0, cpu, ("[]", f"[[{VROWS}, {H}], [{MB}, {SEQ}], [], [], []]", "[]"))
        add("aten::dropout", 4, 0, cpu, ("[[1, 2, 0, 8, 4, 'cpu'], 0.1, True]", "[[8], [], []]", "[]"))
        coll(7, F, RS)
        for i in range(2 * L):
            if i % 2 == 0:
                layer_ops(i // 2)
            coll(2, F // TP, AG); coll(7, F, RS)
        coll(2, F // TP, AG)
        add("aten::cross_entropy_loss", 4, 0, cpu, ("[[1, 2, 0, 8, 4, 'cpu'], [3, 4, 0, 8, 8, 'cpu'], '<None>', 1, -100, 0.1]", "[[8], [], [], [], [], []]", "[]"))
        coll(0, TOK * 4, AR); coll(0, TOK * 8, AR)
        coll(2, F // TP, AG); coll(7, F, RS)
        for i in range(2 * L):
            coll(2, F // TP, AG); coll(2, F // TP, AG); coll(7, F, RS)
        coll(2, F // TP, AG)
    add("Optimizer.step#AdamW.step", 4, 0, cpu)
    add("aten::_fused_adamw_", 4, 0, cpu, ("[[[1]], [], [[2]], 0.0003, 0.9, 0.95, 0.1, 0.0, False, False, '<None>', '<None>']", "[[[8]], [], [[8]], [], [], [], [], [], [], [], [], []]", "[]"))
    add("sm90_xmma_gemm_bf16bf16_bf16f32_f32_tn_n_tilesize128x128x64_stage4", 4, 3600, gpu)
    msgs[0] = f_len(1, b"0.0.4") + b"".join(f_len(2, attr(k, v)) for k, v in
                                             {"schema": "1.0.2-chakra.0.0.4", "pid": 48121, "time": "2026-03-02 11:20:41", "start_ts": 1000000, "finish_ts": (state["t"] - 1000000) // 1000 + 1000000, "rank": 0}.items())
    with open(path, "wb") as fh:
        for m in msgs:
            fh.write(vi(len(m)) + m)
    return len(msgs)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    print(make(sys.argv[1]), "records written to", sys.argv[1])
