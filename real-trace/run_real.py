"""Tier R: run the solver on real Chakra traces that stay on this machine.

    python3 real-trace/run_real.py <file.et | dir of .et files> [--truth truth.json] [--tp N] [--max-ranks K]

What it does
  * reads each .et in place (never copies or moves a trace), runs the solver, prints the report summary;
  * when several ranks are given, checks that their collective sequences agree (SPMD) and solves one rank;
  * with --truth (a local JSON you write: {"layers":..,"hidden":..,"tp":..,"microbatches":..,"model":"..."}) scores the answer field by field;
  * writes the derived result (not the trace) to real-trace/out/, which is git-ignored together with real-trace/truth/.

Real traces and anything derived from them are never committed. The runner refuses to write its output anywhere that git does not ignore.
"""
import argparse, glob, json, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from archaudit import events, solver, report, catalog


def _ignored(path):
    r = subprocess.run(["git", "check-ignore", "-q", path], cwd=os.path.join(HERE, ".."))
    return r.returncode == 0


def _assume_group(tr, n):
    fixed = 0
    ev = []
    for k, b, g in tr.events:
        if g in (0, None) and k in ("ALLGATHER", "REDUCESCATTER", "ALLREDUCE", "ALLTOALL", "BROADCAST"):
            g, fixed = n, fixed + 1
        ev.append((k, b, g))
    tr.events = ev
    if fixed:
        tr.notes.append(f"group size {n} assumed for {fixed} collectives that carry no process-group size (--tp {n}); this is a stated assumption, not read from the file")


def _files(paths):
    out = []
    for p in paths:
        out += sorted(glob.glob(os.path.join(p, "*.et"))) if os.path.isdir(p) else [p]
    return out


def score(res, truth):
    f, L = res["fields"], res["layout"]
    got = {"layers": f.get("layers", {}).get("value"), "hidden": f.get("hidden", {}).get("value"),
           "tp": L.get("tp", {}).get("value"), "microbatches": L.get("microbatches", {}).get("value")}
    return {k: ("not answered" if got[k] is None else "right" if got[k] == truth[k] else f"WRONG (got {got[k]}, truth {truth[k]})") for k in truth if k in got}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--truth")
    ap.add_argument("--tp", type=int)
    ap.add_argument("--max-ranks", type=int, default=4, help="ranks to cross-check for agreement (the first is solved)")
    ap.add_argument("--exposure", action="store_true", help="also print the ledger of what the file gives away (reads operator names, durations, metadata)")
    ap.add_argument("--out", default=os.path.join(HERE, "out"))
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    if not _ignored(os.path.join(a.out, "x.json")):
        sys.exit(f"refusing to write derived results to {a.out}: git does not ignore it")
    files = _files(a.paths)
    if not files:
        sys.exit("no .et files found")
    traces = []
    for p in files[: max(a.max_ranks, 1)]:
        t0 = time.time()
        tr = events.from_et(p)
        if a.tp:
            _assume_group(tr, a.tp)
        print(f"read {os.path.basename(p)}: {len(tr.events)} collectives in {time.time() - t0:.1f}s", file=sys.stderr)
        traces.append((p, tr))
    tr = traces[0][1]
    agree = None
    if len(traces) > 1:
        ref = [(k, b) for k, b, g in tr.events]
        same = [os.path.basename(p) for p, t in traces[1:] if [(k, b) for k, b, g in t.events] == ref]
        agree = {"compared": len(traces) - 1, "identical_sequence": len(same)}
        if len(same) != len(traces) - 1:
            tr.notes.append(f"only {len(same)} of {len(traces) - 1} other ranks have the same (kind, bytes) sequence: this is not a plain SPMD trace")
    res = solver.solve(tr, catalog.load())
    res["source"] = os.path.basename(files[0])
    if agree:
        res["rank_agreement"] = agree
    print(report.render(res))
    summary = {"file": os.path.basename(files[0]), "family": res["family"], "rank_agreement": agree}
    if a.truth:
        truth = json.load(open(a.truth))
        summary["score"] = score(res, truth)
        summary["truth_model"] = truth.get("model")
        print("\nAgainst the stated truth (" + str(truth.get("model")) + "): " + json.dumps(summary["score"]))
        names = [c["name"] for c in res["candidates"]]
        print("Candidates:", names)
        summary["candidates"] = names
    if a.exposure:
        from archaudit import exposure
        scan = exposure.scan_file(files[0])
        from archaudit import shapes
        sh = shapes.derive(shapes.scan(files[0]), (res["layout"].get("tp") or {}).get("value") or a.tp or 1, (res["fields"].get("tokens_per_microbatch") or {}).get("value"), (res["layout"].get("recompute_layers") or {}).get("value") or 0, (res["fields"].get("layers") or {}).get("value"), (res["layout"].get("microbatches") or {}).get("value"))
        rows = exposure.build(res, scan, sh)
        print("\nWhat this file gives away\n" + exposure.render(rows))
        summary["exposure"] = rows
    out = os.path.join(a.out, os.path.splitext(os.path.basename(files[0]))[0] + ".result.json")
    json.dump({"summary": summary, "result": res}, open(out, "w"), indent=1)
    print(f"\nderived result written to {out} (git-ignored)")


if __name__ == "__main__":
    main()
