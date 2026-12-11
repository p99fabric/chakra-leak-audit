#!/usr/bin/env python3
"""Check the blind-test case files (stdlib only).
  - every cases/*.events.json has format trace-events/1, id equal to the file name, integer world and rank, a source string, and a non-empty list of [kind, int bytes, int group_size]
  - every dev case has dev/truth/<id>.truth.json; every held-out case has an entry in heldout/truth.sealed.json (only its KEYS are read here)
  - truth files carry the required fields; no truth for a case that does not exist
Exit status 1 on any problem."""
import glob, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
KINDS = {"ALLGATHER", "REDUCESCATTER", "ALLREDUCE", "BROADCAST", "ALLTOALL"}
MODEL_KEYS = {"name", "layers", "hidden", "seq", "micro_batch", "vocab", "ffn", "heads", "kv_heads", "experts", "gated_mlp", "dtype_bytes"}
LAYOUT_KEYS = {"tp", "pp", "dp", "sequence_parallel", "fsdp", "microbatches", "world"}
bad = []


def err(msg): bad.append(msg)


def check_case(path):
    cid = os.path.basename(path)[:-len(".events.json")]
    try: d = json.load(open(path))
    except Exception as e: err("%s: unreadable (%s)" % (path, e)); return cid
    if d.get("format") != "trace-events/1": err("%s: format" % cid)
    if d.get("id") != cid: err("%s: id field %r differs from file name" % (cid, d.get("id")))
    for k in ("world", "rank"):
        if not isinstance(d.get(k), int) or isinstance(d.get(k), bool): err("%s: %s not an int" % (cid, k))
    if isinstance(d.get("world"), int) and isinstance(d.get("rank"), int) and not (0 <= d["rank"] < d["world"]): err("%s: rank outside world" % cid)
    if not isinstance(d.get("source"), str) or not d["source"]: err("%s: source" % cid)
    ev = d.get("events")
    if not isinstance(ev, list) or not ev: err("%s: events empty or not a list" % cid); return cid
    for i, e in enumerate(ev):
        if not (isinstance(e, list) and len(e) == 3 and e[0] in KINDS and all(isinstance(x, int) and not isinstance(x, bool) for x in e[1:]) and e[1] > 0 and e[2] > 0):
            err("%s: event %d malformed: %r" % (cid, i, e)); break
        if isinstance(d.get("world"), int) and e[2] > d["world"]: err("%s: event %d group larger than world" % (cid, i)); break
    return cid


def check_truth(cid, t):
    if t.get("id") != cid: err("truth %s: id mismatch" % cid)
    if t.get("tier") != "F": err("truth %s: tier" % cid)
    for k in ("framework", "run_notes"):
        if not isinstance(t.get(k), str): err("truth %s: %s" % (cid, k))
    m, l = t.get("model", {}), t.get("layout", {})
    if not MODEL_KEYS <= set(m): err("truth %s: model keys missing %s" % (cid, sorted(MODEL_KEYS - set(m))))
    if not LAYOUT_KEYS <= set(l): err("truth %s: layout keys missing %s" % (cid, sorted(LAYOUT_KEYS - set(l))))
    if LAYOUT_KEYS <= set(l) and l["tp"] * l["pp"] * l["dp"] != l["world"]: err("truth %s: tp x pp x dp != world" % cid)


def main():
    for split in ("dev", "heldout"):
        cases = sorted(glob.glob(os.path.join(HERE, split, "cases", "*.events.json")))
        ids = [check_case(p) for p in cases]
        if split == "dev":
            truth = {os.path.basename(p)[:-len(".truth.json")]: p for p in glob.glob(os.path.join(HERE, "dev", "truth", "*.truth.json"))}
            for cid in ids:
                if cid not in truth: err("dev case %s has no truth" % cid)
                else: check_truth(cid, json.load(open(truth[cid])))
            for cid in truth:
                if cid not in ids: err("dev truth %s has no case" % cid)
        else:
            sp = os.path.join(HERE, "heldout", "truth.sealed.json")
            if not os.path.exists(sp): err("heldout/truth.sealed.json missing"); sealed = {}
            else: sealed = json.load(open(sp))
            for cid in ids:
                if cid not in sealed: err("held-out case %s has no sealed truth" % cid)
            for cid in sealed:
                if cid not in ids: err("sealed truth %s has no case" % cid)
            # structure check of the entries without printing any value
            for cid in ids:
                if cid in sealed: check_truth(cid, sealed[cid])
        print("%-8s %d cases" % (split, len(ids)))
    for b in bad: print("PROBLEM:", b)
    print("OK" if not bad else "%d problem(s)" % len(bad))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
