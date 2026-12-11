#!/usr/bin/env python3
"""Generate the torchtitan (FSDP2) blind-test cases.
dev:     the three recordings made earlier with the same launcher (converted, not re-run; --verify re-runs one and compares).
heldout: runs vendor/titan/titan_run.py (an unmodified torchtitan checkout, `--comm-backend fake`, fake tensors) for each held-out recipe and world size.
Usage: PYTHON=<python with torch + torchtitan requirements> python make_titan.py [dev|heldout|all] [--only <id> ...] [--verify]
Model dimensions in the truth are read from torchtitan's own config objects by titan_dims.py."""
import json, os, subprocess, sys
from _common import *

VENDOR = os.path.join(HERE, "vendor", "titan")
RECORDED = os.environ.get("TITAN_RECORDED", "")             # directory of earlier torchtitan recordings (only the three converted dev cases use it)


def git_hash():
    return subprocess.run(["git", "-C", TORCHTITAN, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def env_for(world, out):
    return dict(os.environ, NGPU=str(world), LOCAL_RANK="0", FAKE_TENSORS="1", OUT=out, PYTHONPATH=VENDOR + ":" + TORCHTITAN, PYTHONWARNINGS="ignore")


def dims(recipe):
    p = subprocess.run([PYTHON, os.path.join(HERE, "titan_dims.py"), VENDOR, recipe], capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=TORCHTITAN), cwd=TORCHTITAN)
    line = [l for l in p.stdout.splitlines() if l.startswith("DIMS ")]
    if not line: raise SystemExit("dims failed for %s: %s" % (recipe, p.stderr[-600:]))
    return json.loads(line[0][5:])


NAMES = {"llama3_8b_short": "Llama 3 8B (torchtitan flavor 8B)", "llama3_70b_short": "Llama 3 70B (torchtitan flavor 70B)", "qwen3_8b_short": "Qwen3 8B (torchtitan flavor 8B)",
         "qwen3_32b_short": "Qwen3 32B (torchtitan flavor 32B)", "llama3_debug_sdpa": "Llama 3 debugmodel (torchtitan)"}


def truth_for(cid, recipe, world, extra_notes):
    d = dims(recipe)
    assert d["tp"] == 1 and d["pp"] == 1
    notes = ["torchtitan FSDP2 over all %d ranks (data_parallel_shard_degree=-1, no tensor/pipeline parallel); one training step = one micro-batch" % world,
             "recipe '%s' run at %d tokens per micro-batch per rank (the recipe's short sequence, NOT the model's public context length of %d); micro_batch 1" % (recipe, d["seq"], d["max_context_length"]) if d["max_context_length"] != d["seq"] else
             "recipe '%s' run at %d tokens per micro-batch per rank" % (recipe, d["seq"]),
             "parameter all-gathers are bf16 (shard elements x 2 bytes) and gradient reduce-scatters are fp32 (x 4): torchtitan's default mixed precision; dtype_bytes is the all-gather dtype",
             "sequence_parallel is false in the truth because tp=1 (the recipe's flag has no effect)"]
    if d["qk_norm"]: notes.append("attention has per-head q/k RMSNorm (explicit head_dim %d)" % d["head_dim"])
    notes += extra_notes
    return {"id": cid, "tier": "F", "framework": "torchtitan %s (FSDP2, fake process group)" % git_hash()[:12],
            "model": {"name": NAMES[recipe], "layers": d["layers"], "hidden": d["hidden"], "seq": d["seq"], "micro_batch": 1, "vocab": d["vocab"], "ffn": d["ffn"],
                      "heads": d["heads"], "kv_heads": d["kv_heads"], "experts": 0, "gated_mlp": d["gated_mlp"], "dtype_bytes": 2},
            "layout": {"tp": 1, "pp": 1, "dp": world, "sequence_parallel": False, "fsdp": True, "microbatches": 1, "world": world},
            "run_notes": "; ".join(notes)}


def source(): return "torchtitan %s fake process group" % git_hash()[:12]


DEV = [("titan_llama3_8b_w16", "llama3_8b_short", 16, "titan_llama3_8b_w16.json"),
       ("titan_qwen3_8b_w16", "qwen3_8b_short", 16, "titan_qwen3_8b_w16.json"),
       ("titan_llama3_debug_w8", "llama3_debug_sdpa", 8, "titan_llama3_debug_w8.json")]
HELD = {"titan_70b_w16": ("llama3_70b_short", 16), "titan_70b_w32": ("llama3_70b_short", 32), "titan_qwen3_32b_w32": ("qwen3_32b_short", 32),
        "titan_8b_w8": ("llama3_8b_short", 8), "titan_8b_w64": ("llama3_8b_short", 64)}


def to_events(raw):
    return [(k, int(b), int(g)) for k, b, g in raw]


def main():
    args = sys.argv[1:]; only = set(); verify = "--verify" in args
    if "--only" in args: i = args.index("--only"); only = set(args[i + 1:]); args = args[:i]
    args = [a for a in args if a != "--verify"]
    which = args[0] if args else "all"
    os.makedirs(SCRATCH, exist_ok=True)
    if which in ("dev", "all"):
        for cid, recipe, world, fn in DEV:
            if only and cid not in only: continue
            rec = json.load(open(os.path.join(RECORDED, fn)))
            ev = to_events(rec["events"])
            assert all(g == world for _, _, g in ev)
            if verify:
                out = os.path.join(SCRATCH, cid + ".verify.json")
                p, secs = run([PYTHON, os.path.join(VENDOR, "titan_run.py"), "--module", "titan_recipes", "--config", recipe, "--comm-backend", "fake"], env_for(world, out), TORCHTITAN)
                again = to_events(json.load(open(out))["events"])
                print("verify %s: re-run %.0fs, identical to recording: %s" % (cid, secs, again == ev), flush=True)
            write_case("dev", cid, world, 0, source() + " (recording from earlier-recordings/%s, torch %s)" % (fn, rec.get("torch")), ev)
            write_dev_truth(cid, truth_for(cid, recipe, world, ["events converted from an earlier recording made with the same launcher and recipe, not re-run for this set (see --verify)"]))
            log_run(cid, {"framework": "torchtitan", "seconds": None, "events": len(ev), "note": "converted from an existing recording"})
            print("dev  %-24s %d events (converted)" % (cid, len(ev)))
    if which in ("heldout", "all"):
        ids = opaque_ids(); sealed = {}
        for key, (recipe, world) in HELD.items():
            oid = ids[key]
            if only and oid not in only: continue
            out = os.path.join(SCRATCH, oid + ".raw.json")
            if os.path.exists(out): os.remove(out)
            p, secs = run([PYTHON, os.path.join(VENDOR, "titan_run.py"), "--module", "titan_recipes", "--config", recipe, "--comm-backend", "fake"], env_for(world, out), TORCHTITAN)
            if not os.path.exists(out):
                print("FAILED %s (skipped): %s" % (oid, p.stderr[-500:].replace(recipe, "<recipe>"))); log_run(oid, {"framework": "torchtitan", "failed": True}); continue
            ev = to_events(json.load(open(out))["events"])
            if not ev or any(g != world for _, _, g in ev):
                print("FAILED %s (skipped): bad events" % oid); continue
            write_case("heldout", oid, world, 0, source(), ev)
            t = truth_for(oid, recipe, world, []); t["requested_id"] = key
            sealed[oid] = t
            merge_sealed({oid: t})
            log_run(oid, {"framework": "torchtitan", "seconds": round(secs, 1), "events": len(ev)})
            print("heldout %-8s %6.0fs %d events" % (oid, secs, len(ev)), flush=True)


if __name__ == "__main__":
    main()
