"""Score the solver against truth files. Usage: python3 blind-test/score.py <dir with cases/ and truth/ (or truth.sealed.json)>

Per case: exact-field accuracy (layers, hidden, tp, micro-batches), whether the true model is inside the consistent candidate set, and that set's size.
A field that the solver marks ambiguous or leaves out counts as 'not answered', not as wrong. A field with a value that differs is WRONG.
"""
import glob, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from archaudit import events, solver, catalog


def truth_of(d, cid):
    p = os.path.join(d, "truth", cid + ".truth.json")
    if os.path.exists(p):
        return json.load(open(p))
    s = json.load(open(os.path.join(d, "truth.sealed.json")))
    return s[cid] if isinstance(s, dict) and cid in s else next(x for x in s if x["id"] == cid)


def main(d):
    models = catalog.load()
    rows, tot = [], {}
    for p in sorted(glob.glob(os.path.join(d, "cases", "*.events.json"))):
        cid = os.path.basename(p)[:-len(".events.json")]
        t = truth_of(d, cid)
        r = solver.solve(events.from_json(p), models)
        f, L = r["fields"], r["layout"]
        got = {"layers": f.get("layers", {}).get("value"), "hidden": f.get("hidden", {}).get("value"),
               "tp": L.get("tp", {}).get("value"), "microbatches": L.get("microbatches", {}).get("value")}
        want = {"layers": t["model"]["layers"], "hidden": t["model"]["hidden"], "tp": t["layout"]["tp"], "microbatches": t["layout"]["microbatches"]}
        fsdp_truth = bool(t["layout"].get("fsdp"))
        if fsdp_truth:                                   # tensor parallelism and hidden size are not read from an FSDP trace; micro-batches = forward passes
            got["microbatches"] = L.get("forward_passes", {}).get("value")
            got["tp"] = 1 if "fsdp2" in r["family"] else got["tp"]
        if t["model"].get("layers_per_stage"):
            want["layers_per_stage"] = t["model"]["layers_per_stage"]
            got["layers_per_stage"] = f.get("layers_per_stage", {}).get("value")
            want["stage_role"] = t["layout"]["stage_role"]
            got["stage_role"] = L.get("stage_role", {}).get("value")
        status = {k: ("not answered" if got[k] is None else "right" if got[k] == want[k] else "WRONG") for k in want}
        if fsdp_truth and "fsdp2" not in r["family"]:
            status["family"] = "WRONG"
        elif not fsdp_truth and "fsdp2" in r["family"]:
            status["family"] = "WRONG"
        names = [c["name"] for c in r["candidates"]]
        inside = any(c["dims"]["layers"] == t["model"]["layers"] and c["dims"]["hidden"] == t["model"]["hidden"] and
                     (not t["model"].get("ffn") or c["dims"]["ffn"] == t["model"]["ffn"]) and
                     (not t["model"].get("kv_heads") or c["dims"]["kv_heads"] == t["model"]["kv_heads"]) for c in r["candidates"])
        rows.append((cid, status, inside, len(names), r["family"]))
        for k, v in status.items():
            tot[k] = tot.setdefault(k, {}); tot[k][v] = tot[k].get(v, 0) + 1
        tot["truth_in_candidates"] = tot.setdefault("truth_in_candidates", {}); tot["truth_in_candidates"][inside] = tot["truth_in_candidates"].get(inside, 0) + 1
    for cid, st, inside, n, fam in rows:
        print(f"{cid:<34} {' '.join(f'{k}={v}' for k, v in st.items())}  truth-in-set={inside}  set-size={n}")
    print("\nTotals:")
    for k, v in tot.items():
        print(f"  {k}: {v}")
    print(f"  mean candidate-set size: {sum(r[3] for r in rows) / max(len(rows), 1):.1f} of {len(models)} catalog entries")


if __name__ == "__main__":
    main(sys.argv[1])
