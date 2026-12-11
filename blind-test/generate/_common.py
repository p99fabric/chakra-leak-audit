"""Shared helpers for the blind-test case generators (stdlib only)."""
import json, os, random, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
BT = os.path.dirname(HERE)                                   # blind-test/
PYTHON = os.environ.get("PYTHON", sys.executable)          # a Python with torch (+ megatron-core 0.20.0, or torchtitan's requirements)
TORCHTITAN = os.environ.get("TORCHTITAN", "")              # path of a torchtitan checkout (only make_titan.py needs it)
import tempfile
SCRATCH = os.environ.get("SCRATCH", os.path.join(tempfile.gettempdir(), "blind_test_scratch"))   # raw framework outputs; kept OUT of the repo because raw files carry the held-out model config
RUN_LOG = os.path.join(HERE, "run_log.json")
KINDS = ("ALLGATHER", "REDUCESCATTER", "ALLREDUCE", "BROADCAST", "ALLTOALL")

# Held-out ids are opaque on purpose (a name like "mistral7b_tp4" would give the answer away). The order is a fixed shuffle
# so the position of a case does not reveal its family either.
HELDOUT_SEED = 20261211


MEGATRON_HELD = ["mistral_tp4", "mistral_tp8", "qwen7b_tp4", "qwen72b_tp8", "yi34b_tp8", "gpt3_tp8", "gpt3_tp16", "llama31_405b_tp16", "custom_a", "llama2_7b_fp32", "llama2_7b_s2048_mbs2"]
TITAN_HELD = ["titan_70b_w16", "titan_70b_w32", "titan_qwen3_32b_w32", "titan_8b_w8", "titan_8b_w64"]


def opaque_ids(keys=None):
    keys = list(keys or (MEGATRON_HELD + TITAN_HELD))
    random.Random(HELDOUT_SEED).shuffle(keys)
    return {k: "ho_%02d" % (i + 1) for i, k in enumerate(keys)}


def dirs(split):
    base = os.path.join(BT, split)
    cases = os.path.join(base, "cases")
    os.makedirs(cases, exist_ok=True)
    if split == "dev":
        os.makedirs(os.path.join(base, "truth"), exist_ok=True)
    return base, cases


def write_case(split, cid, world, rank, source, events):
    base, cases = dirs(split)
    assert events and all(e[0] in KINDS and isinstance(e[1], int) and isinstance(e[2], int) for e in events)
    json.dump({"format": "trace-events/1", "id": cid, "world": world, "rank": rank, "source": source,
               "events": [list(e) for e in events]}, open(os.path.join(cases, cid + ".events.json"), "w"), separators=(",", ":"))


def write_dev_truth(cid, truth):
    base, _ = dirs("dev")
    json.dump(truth, open(os.path.join(base, "truth", cid + ".truth.json"), "w"), indent=1)


def merge_sealed(entries, split="heldout"):
    """entries: dict id -> truth. Merged into <split>/truth.sealed.json (written, never printed or re-read for display)."""
    base, _ = dirs(split)
    path = os.path.join(base, "truth.sealed.json")
    cur = json.load(open(path)) if os.path.exists(path) else {}
    cur.update(entries)
    json.dump(cur, open(path, "w"), indent=1, sort_keys=True)


def log_run(cid, info):
    cur = json.load(open(RUN_LOG)) if os.path.exists(RUN_LOG) else {}
    cur[cid] = info
    json.dump(cur, open(RUN_LOG, "w"), indent=1, sort_keys=True)


def run(cmd, env, cwd, timeout=None):
    t = time.time()
    p = subprocess.run(cmd, env=env, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    return p, time.time() - t


def opaque_ids2(keys, seed=20261212, prefix="h2_"):
    """Ids for the second held-out set (written before the hidden-size change; see blind-test/RESULTS.md)."""
    keys = list(keys)
    random.Random(seed).shuffle(keys)
    return {k: "%s%02d" % (prefix, i + 1) for i, k in enumerate(keys)}
