#!/usr/bin/env python3
"""Generate the Megatron-core blind-test cases by running vendor/megatron/dry_run.py (real megatron-core 0.20.0 code, CPU, fake tensors, fake process group).
Usage: PYTHON=<python with torch+megatron-core> python make_megatron.py [dev|heldout|all] [--only <id> ...]
One dry-run process = ONE micro-batch of ONE tensor-parallel rank (forward + loss + backward, sequence parallel on); the case's events are that list repeated M times."""
import json, os, sys
from _common import *

SOURCE = "megatron-core 0.20.0 dry run (fake tensors)"
VENDOR = os.path.join(HERE, "vendor", "megatron")

# name -> public model dims (what the truth records)
MODELS = {
 "llama2_7b":   dict(name="Llama-2 7B",   layers=32,  hidden=4096,  seq=4096, vocab=32000,  ffn=11008, heads=32,  kv=32, gated=True),
 "llama2_13b":  dict(name="Llama-2 13B",  layers=40,  hidden=5120,  seq=4096, vocab=32000,  ffn=13824, heads=40,  kv=40, gated=True),
 "llama2_70b":  dict(name="Llama-2 70B",  layers=80,  hidden=8192,  seq=4096, vocab=32000,  ffn=28672, heads=64,  kv=8,  gated=True),
 "llama3_8b":   dict(name="Llama-3 8B",   layers=32,  hidden=4096,  seq=8192, vocab=128256, ffn=14336, heads=32,  kv=8,  gated=True),
 "mistral_7b":  dict(name="Mistral-7B",   layers=32,  hidden=4096,  seq=8192, vocab=32000,  ffn=14336, heads=32,  kv=8,  gated=True),
 "qwen25_7b":   dict(name="Qwen2.5-7B",   layers=28,  hidden=3584,  seq=4096, vocab=152064, ffn=18944, heads=28,  kv=4,  gated=True),
 "qwen25_72b":  dict(name="Qwen2.5-72B",  layers=80,  hidden=8192,  seq=4096, vocab=152064, ffn=29568, heads=64,  kv=8,  gated=True),
 "yi_34b":      dict(name="Yi-34B",       layers=60,  hidden=7168,  seq=4096, vocab=64000,  ffn=20480, heads=56,  kv=8,  gated=True),
 "gpt3_175b":   dict(name="GPT-3 175B",   layers=96,  hidden=12288, seq=2048, vocab=50257,  ffn=49152, heads=96,  kv=96, gated=False),
 "llama31_405b":dict(name="Llama-3.1 405B", layers=126, hidden=16384, seq=8192, vocab=128256, ffn=53248, heads=128, kv=8, gated=True),
 "custom_b":    dict(name="custom_b (not a public model)", layers=44, hidden=6144, seq=4096, vocab=32000, ffn=16384, heads=48, kv=8, gated=True),
 "custom_a":    dict(name="custom_a (not a public model)", layers=48, hidden=5120, seq=4096, vocab=32000, ffn=17408, heads=40, kv=8, gated=True),
}

# (id, model, tp, dp, M, micro_batch, seq override)
DEV = [
 ("llama2_7b_tp2",  "llama2_7b",  2, 4, 4, 1, None),
 ("llama2_7b_tp4",  "llama2_7b",  4, 2, 4, 1, None),
 ("llama2_7b_tp8",  "llama2_7b",  8, 2, 4, 1, None),
 ("llama2_13b_tp4", "llama2_13b", 4, 4, 4, 1, None),
 ("llama2_13b_tp8", "llama2_13b", 8, 1, 4, 1, None),
 ("llama2_70b_tp8", "llama2_70b", 8, 4, 4, 1, None),
 ("llama3_8b_tp4",  "llama3_8b",  4, 2, 4, 1, None),
 ("llama2_7b_tp4_mbs2", "llama2_7b", 4, 2, 2, 2, None),
]
HELD = [
 ("mistral_tp4",   "mistral_7b",   4,  2, 4, 1, None),
 ("mistral_tp8",   "mistral_7b",   8,  1, 8, 1, None),
 ("qwen7b_tp4",    "qwen25_7b",    4,  4, 8, 1, None),
 ("qwen72b_tp8",   "qwen25_72b",   8,  2, 4, 1, None),
 ("yi34b_tp8",     "yi_34b",       8,  2, 8, 1, None),
 ("gpt3_tp8",      "gpt3_175b",    8,  4, 4, 1, None),
 ("gpt3_tp16",     "gpt3_175b",    16, 2, 8, 1, None),
 ("llama31_405b_tp16", "llama31_405b", 16, 2, 4, 1, None),
 ("custom_a",      "custom_a",     8,  2, 8, 1, None),
 ("llama2_7b_fp32","llama2_7b",    4,  2, 4, 1, None),
 ("llama2_7b_s2048_mbs2", "llama2_7b", 4, 4, 8, 2, 2048),
]
# Second held-out set. Written and generated BEFORE the solver's hidden-size handling was changed (commit order is the record); the cases were chosen by the
# author of the change, so this tests the change on fresh traces but is not a blind set. Four fp32 runs (one custom, so the catalog cannot settle it), three bf16 controls.
HELD2 = [
 ("llama2_13b_fp32",  "llama2_13b",  4, 2, 4, 1, None),
 ("mistral_7b_fp32",  "mistral_7b",  8, 1, 4, 1, None),
 ("qwen7b_fp32",      "qwen25_7b",   4, 2, 6, 1, None),
 ("custom_b_fp32",    "custom_b",    4, 2, 4, 1, None),
 ("llama3_8b_bf16_tp2","llama3_8b",  2, 4, 6, 1, None),
 ("yi34b_bf16_tp4",   "yi_34b",      4, 2, 4, 1, None),
 ("custom_b_bf16",    "custom_b",    8, 1, 4, 1, None),
]
# dtype: only the fp32 cases differ
def dtype_bytes(key): return 4 if "_fp32" in key else 2


def run_case(key_id, mkey, tp, dp, M, mbs, dtype_b, seq_override, split, out_id):
    m = dict(MODELS[mkey]); public_seq = seq_override or m["seq"]
    world = tp * dp
    rank = 3 if world > 3 else 0
    notes = []
    # collectives of tensor parallel + sequence parallel depend on layers, hidden, tokens = seq x micro-batch, tp, dtype; the dry run records ONE sequence of length SEQ, so a micro-batch of mbs is
    # run as a sequence of seq x mbs (same token count, same bytes in every collective).
    run_seq = public_seq * mbs
    if mbs > 1: notes.append("dry run has no micro-batch knob: ran SEQ=%d (= seq %d x micro_batch %d), the same token count and the same bytes in every collective" % (run_seq, public_seq, mbs))
    groups = m["kv"] if m["kv"] % tp == 0 else tp
    if groups != m["kv"]: notes.append("query groups raised from %d to %d (Megatron needs num_query_groups divisible by tp=%d); collectives do not depend on them" % (m["kv"], groups, tp))
    vocab = m["vocab"]
    if vocab % tp:
        vocab = -(-vocab // (128 * tp)) * 128 * tp
        notes.append("vocab padded from %d to %d for the run (Megatron pads the embedding to a multiple of 128 x tp); collectives do not depend on it" % (m["vocab"], vocab))
    if not m["gated"]:
        notes.append("the dry run is hard-wired to a Llama-style block (RMSNorm, gated-GLU MLP, rope, fused cross entropy): the public model has a non-gated MLP, LayerNorm and learned positions; the run used the given ffn with a gated MLP. Tensor-parallel collectives do not depend on it, but a real run of this model could issue a different embedding/loss collective pattern")
    notes.append("Megatron dry run records no data-parallel gradient traffic and no pipeline send/recv; dp=%d is truth only, pp=1" % dp)
    env = dict(os.environ, FAKE="1", WORLD=str(world), TP=str(tp), RANK=str(rank), LAYERS=str(m["layers"]), HIDDEN=str(m["hidden"]), SEQ=str(run_seq), HEADS=str(m["heads"]),
               GROUPS=str(groups), FFN=str(m["ffn"]), VOCAB=str(vocab), OUT=os.path.join(SCRATCH, out_id + ".raw.json"))
    if dtype_b == 2: env["DTYPE"] = "bf16"
    else: env.pop("DTYPE", None)
    os.makedirs(SCRATCH, exist_ok=True)
    p, secs = run([PYTHON, "dry_run.py"], env, VENDOR)
    if p.returncode:
        print("FAILED", out_id, p.stderr[-800:]); return None
    raw = json.load(open(env["OUT"]))
    one = [(e["kind"], int(e["bytes"]), int(e["group_size"])) for e in raw["events"]]
    assert raw["config"]["tp"] == tp and all(g == tp for _, _, g in one), "group size is not tp"
    events = one * M
    write_case(split, out_id, world, rank, SOURCE, events)
    truth = {"id": out_id, "tier": "F", "framework": "megatron-core 0.20.0 (dry run)",
             "model": {"name": m["name"], "layers": m["layers"], "hidden": m["hidden"], "seq": public_seq, "micro_batch": mbs, "vocab": m["vocab"], "ffn": m["ffn"], "heads": m["heads"],
                       "kv_heads": m["kv"], "experts": 0, "gated_mlp": m["gated"], "dtype_bytes": dtype_b},
             "layout": {"tp": tp, "pp": 1, "dp": dp, "sequence_parallel": True, "fsdp": False, "microbatches": M, "world": world},
             "run_notes": "; ".join(notes)}
    info = {"framework": "megatron", "seconds": round(secs, 1), "events": len(events)}
    if split == "dev": info.update(events_per_microbatch=len(one), microbatches=M)       # held-out: nothing beyond the event count (M and the per-micro-batch period are part of the answer)
    log_run(out_id, info)
    print("%-10s %-24s %6.1fs  %d events" % (split, out_id, secs, len(events)), flush=True)
    return truth


def main():
    args = sys.argv[1:]; only = set()
    if "--only" in args: i = args.index("--only"); only = set(args[i + 1:]); args = args[:i]
    which = args[0] if args else "all"
    if which in ("dev", "all"):
        for (cid, mk, tp, dp, M, mbs, so) in DEV:
            if only and cid not in only: continue
            t = run_case(cid, mk, tp, dp, M, mbs, dtype_bytes(cid), so, "dev", cid)
            if t: write_dev_truth(cid, t)
    if which in ("heldout", "all"):
        ids = opaque_ids()
        sealed = {}
        for (cid, mk, tp, dp, M, mbs, so) in HELD:
            if only and ids[cid] not in only: continue
            t = run_case(cid, mk, tp, dp, M, mbs, dtype_bytes(cid), so, "heldout", ids[cid])
            if t: t["requested_id"] = cid; sealed[ids[cid]] = t
        if sealed: merge_sealed(sealed)

def main2():
    ids = opaque_ids2([h[0] for h in HELD2])
    sealed = {}
    for (cid, mk, tp, dp, M, mbs, so) in HELD2:
        t = run_case(cid, mk, tp, dp, M, mbs, dtype_bytes(cid), so, "heldout2", ids[cid])
        if t: t["requested_id"] = cid; sealed[ids[cid]] = t
    if sealed: merge_sealed(sealed, "heldout2")


if __name__ == "__main__":
    if sys.argv[1:2] == ["heldout2"]:
        main2()
    else:
        main()
