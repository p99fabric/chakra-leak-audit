#!/usr/bin/env python3
"""Pipeline-parallel blind-test cases: ONE rank of ONE stage.
Usage: PYTHON=<python with torch+megatron-core> python make_pipeline.py [dev|heldout3]

What is real and what is composed. The tensor/sequence-parallel collectives of the stage are issued by real megatron-core 0.20.0 code (vendor/megatron/dry_run.py with PP set,
one forward + one backward of the stage's layers, fake tensors). The point-to-point events are COMPOSED here: Megatron's non-interleaved 1F1B order (warm-up of pp-stage-1
forwards, then one forward and one backward per step, then the cool-down backwards), each activation or gradient being one SEND or RECV of seq/tp x hidden x dtype bytes
(the shape Megatron uses with sequence parallelism). The order matches the golden schedules in scripts/megatron_mock/data/pipeline_schedule_golden.json of the engine repo.
No real pipeline trace exists in what we hold, so the SEND/RECV format of a real Chakra file is an assumption (group size 0: the file does not name one)."""
import json, os, sys
from _common import *
from make_megatron import MODELS, SOURCE, VENDOR

# (id, model, tp, pp, dp, M, stage)
DEV = [
 ("llama2_7b_tp4_pp2_first",   "llama2_7b",  4, 2, 2, 4, 0),
 ("llama2_13b_tp4_pp2_last",   "llama2_13b", 4, 2, 2, 4, 1),
 ("llama2_70b_tp4_pp4_mid",    "llama2_70b", 4, 4, 2, 6, 1),
 ("llama3_8b_tp2_pp4_last",    "llama3_8b",  2, 4, 2, 8, 3),
 ("qwen7b_tp4_pp2_first",      "qwen25_7b",  4, 2, 4, 4, 0),
]
HELD3 = [
 ("mistral_tp4_pp2_last",   "mistral_7b",   4, 2, 2, 8, 1),
 ("yi34b_tp8_pp4_mid",      "yi_34b",       8, 4, 1, 8, 2),
 ("llama2_70b_tp8_pp8_first","llama2_70b",  8, 8, 1, 8, 0),
 ("qwen72b_tp4_pp4_last",   "qwen25_72b",   4, 4, 2, 8, 3),
 ("custom_a_tp8_pp2_first", "custom_a",     8, 2, 2, 6, 0),
 ("llama2_13b_tp2_pp4_mid", "llama2_13b",   2, 4, 2, 8, 1),
 ("gpt3_tp8_pp4_last",      "gpt3_175b",    8, 4, 1, 8, 3),
 ("llama3_8b_tp8_pp2_first","llama3_8b",    8, 2, 1, 4, 0),
]


def schedule(stage, pp, M):
    """Non-interleaved 1F1B for one stage: list of 'F' / 'B' in order."""
    w = min(pp - stage - 1, M)
    out = ["F"] * w
    for i in range(M - w):
        out += ["F", "B"]
    out += ["B"] * w
    return out


def compose(fwd, bwd, stage, pp, M, p2p_bytes):
    ev = []
    for op in schedule(stage, pp, M):
        if op == "F":
            if stage > 0: ev.append(("RECV", p2p_bytes, 0))
            ev += fwd
            if stage < pp - 1: ev.append(("SEND", p2p_bytes, 0))
        else:
            if stage < pp - 1: ev.append(("RECV", p2p_bytes, 0))
            ev += bwd
            if stage > 0: ev.append(("SEND", p2p_bytes, 0))
    return ev


def run_case(cid, mkey, tp, pp, dp, M, stage, split, out_id):
    m = dict(MODELS[mkey]); seq = m["seq"]
    assert m["layers"] % pp == 0, "layers must divide by pp"
    world = tp * pp
    groups = m["kv"] if m["kv"] % tp == 0 else tp
    vocab = m["vocab"]; notes = []
    if groups != m["kv"]: notes.append("query groups raised from %d to %d (Megatron needs num_query_groups divisible by tp=%d)" % (m["kv"], groups, tp))
    if vocab % tp:
        vocab = -(-vocab // (128 * tp)) * 128 * tp
        notes.append("vocab padded from %d to %d for the run" % (m["vocab"], vocab))
    if not m["gated"]: notes.append("the dry run is hard-wired to a Llama-style block; the public model has a non-gated MLP, LayerNorm and learned positions")
    notes.append("tensor/sequence-parallel collectives: real megatron-core 0.20.0 dry run of one stage; SEND/RECV events composed in 1F1B order (see make_pipeline.py); no data-parallel traffic, dp=%d is truth only" % dp)
    env = dict(os.environ, FAKE="1", WORLD=str(world), TP=str(tp), PP=str(pp), RANK=str(stage * tp), LAYERS=str(m["layers"]), HIDDEN=str(m["hidden"]), SEQ=str(seq), HEADS=str(m["heads"]),
               GROUPS=str(groups), FFN=str(m["ffn"]), VOCAB=str(vocab), OUT=os.path.join(SCRATCH, out_id + ".raw.json"), DTYPE="bf16")
    os.makedirs(SCRATCH, exist_ok=True)
    p, secs = run([PYTHON, "dry_run.py"], env, VENDOR)
    if p.returncode:
        print("FAILED", out_id, p.stderr[-800:]); return None
    raw = json.load(open(env["OUT"]))
    assert raw["config"]["stage"] == stage and raw["config"]["pp"] == pp, raw["config"]
    nf = raw["forward_events"]
    evs = [(e["kind"], int(e["bytes"]), int(e["group_size"])) for e in raw["events"] if e["kind"] in KINDS]
    fwd, bwd = evs[:nf], evs[nf:]
    assert all(g == tp for _, _, g in evs), "group size is not tp"
    p2p = (seq // tp) * m["hidden"] * 2
    events = compose(fwd, bwd, stage, pp, M, p2p)
    base, cases = dirs(split)
    json.dump({"format": "trace-events/1", "id": out_id, "world": world * dp, "rank": stage * tp, "source": SOURCE + "; 1F1B point-to-point composed", "assumed_pp": pp,
               "events": [list(e) for e in events]}, open(os.path.join(cases, out_id + ".events.json"), "w"), separators=(",", ":"))
    role = "first" if stage == 0 else ("last" if stage == pp - 1 else "middle")
    truth = {"id": out_id, "tier": "F+composed", "framework": "megatron-core 0.20.0 (dry run) + composed 1F1B p2p",
             "model": {"name": m["name"], "layers": m["layers"], "hidden": m["hidden"], "seq": seq, "micro_batch": 1, "vocab": m["vocab"], "ffn": m["ffn"], "heads": m["heads"],
                       "kv_heads": m["kv"], "experts": 0, "gated_mlp": m["gated"], "dtype_bytes": 2, "layers_per_stage": m["layers"] // pp},
             "layout": {"tp": tp, "pp": pp, "dp": dp, "sequence_parallel": True, "fsdp": False, "microbatches": M, "world": world * dp, "stage": stage, "stage_role": role},
             "run_notes": "; ".join(notes)}
    log_run(out_id, {"framework": "megatron-pipeline", "seconds": round(secs, 1), "events": len(events)})
    print("%-9s %-28s %5.1fs %d events%s" % (split, out_id, secs, len(events), (" (%s stage)" % role) if split == "dev" else ""), flush=True)
    return truth


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "dev"
    if which == "dev":
        for (cid, mk, tp, pp, dp, M, st) in DEV:
            t = run_case(cid, mk, tp, pp, dp, M, st, "dev", cid)
            if t: write_dev_truth(cid, t)
    else:
        ids = opaque_ids2([h[0] for h in HELD3], seed=20261213, prefix="h3_")
        sealed = {}
        for (cid, mk, tp, pp, dp, M, st) in HELD3:
            t = run_case(cid, mk, tp, pp, dp, M, st, "heldout3", ids[cid])
            if t: t["requested_id"] = cid; sealed[ids[cid]] = t
        merge_sealed(sealed, "heldout3")


if __name__ == "__main__":
    main()
