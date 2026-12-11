"""Scrub a Chakra .et file and show what the audit finds before and after.

  python3 -m archaudit.scrubcli in.et out.et [--tp N] [--size-bits N] [--durations round] [--markdown report.md]

Prints what was removed, whether a simulator sees the same trace, and the exposure ledger side by side: every item the audit lists for the original and what is
left of it in the scrubbed copy. The ledger of the scrubbed copy is produced by the same code, run on the scrubbed file.
"""
import argparse, json, os, sys

from . import events, solver, exposure, catalog, scrub


def ledger(path, tp=None):
    """The exposure rows for one .et file (same pipeline as `archaudit --exposure`)."""
    from . import shapes
    tr = events.load(path)
    if tp:
        tr.events = [(k, b, tp if (g in (0, None) and k not in ("SEND", "RECV")) else g) for k, b, g in tr.events]
    r = solver.solve(tr, catalog.load())
    scan = exposure.scan_file(path)
    shape = None
    try:
        v = lambda d, k: ((r.get(d) or {}).get(k) or {}).get("value")
        shape = shapes.derive(shapes.scan(path), v("layout", "tp") or tp or 1, v("fields", "tokens_per_microbatch"), v("layout", "recompute_layers") or 0, v("fields", "layers"), v("layout", "microbatches"))
    except Exception:
        shape = None
    return exposure.build(r, scan, shape)


def _show(row):
    if row is None or row.get("exposed") == "no" or row.get("value") is None:
        return None
    v = row.get("value")
    if isinstance(v, (list, tuple)) and v and all(isinstance(x, dict) for x in v):
        v = "one of: " + " or ".join(", ".join(f"{k} {x}" for k, x in d.items()) for d in v)
    elif isinstance(v, (list, tuple)) and len(v) > 4:
        v = f"{len(v)} values"
    s = str(v)
    return s if len(s) <= 64 else s[:61] + "..."


def diff(before, after):
    """[(item, before, after, verdict)] over the items of the original's ledger. Verdicts: removed, reduced (still there, less exact), still exposed."""
    a = {r["item"]: r for r in after}
    out = []
    for r in before:
        b = _show(r)
        if b is None:
            continue
        x = _show(a.get(r["item"]))
        if x is None:
            verdict = "removed"
        elif x == b:
            verdict = "still exposed"
        else:
            verdict = "reduced"
        out.append((r["item"], b, x or "-", verdict, r.get("tier"), (a.get(r["item"]) or {}).get("tier") if x else "-"))
    return out


def markdown(rows, stats, same, size_bits, durations):
    n = {k: sum(1 for r in rows if r[3] == k) for k in ("removed", "reduced", "still exposed")}
    L = [f"{len(rows)} items the audit found in the original file: **{n['removed']} removed**, {n['reduced']} reduced, **{n['still exposed']} still exposed**.", "",
         "| item | original | scrubbed | |", "|---|---|---|---|"]
    mark = {"removed": "removed", "reduced": "less exact", "still exposed": "**still exposed**"}
    for item, b, x, verdict, *_ in rows:
        L.append(f"| {item} | {b} | {x} | {mark[verdict]} |")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="archaudit.scrubcli", description="Scrub a Chakra .et file and show what the audit finds before and after.")
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--tp", type=int, help="tensor-parallel size, when the file has no process-group table (a stated assumption)")
    ap.add_argument("--size-bits", type=int, help="round collective sizes to this many significant bits (lossy: changes the simulated volume)")
    ap.add_argument("--durations", choices=("keep", "round"), default="keep", help="'round' keeps two significant digits of every duration (lossy)")
    ap.add_argument("--markdown", help="also write the comparison as markdown to this file")
    a = ap.parse_args(argv)
    st = scrub.scrub(a.src, a.dst, a.size_bits, a.durations)
    lossy = bool(a.size_bits) or a.durations == "round"
    fa, na = scrub.sim_fingerprint(a.src, durations=a.durations == "keep")
    fb, nb = scrub.sim_fingerprint(a.dst, durations=a.durations == "keep")
    same = (fa, na) == (fb, nb)
    print(f"scrubbed {st.nodes} nodes: {st.bytes_in:,} -> {st.bytes_out:,} bytes ({100 * st.bytes_out / st.bytes_in:.0f}%)")
    print("removed:")
    for k, n in st.as_dict()["dropped"].items():
        print(f"  {n:>8}  {k}")
    for n in st.notes:
        print("note:", n)
    if lossy:
        print(f"lossy options on (size-bits={a.size_bits}, durations={a.durations}): the simulator's view is deliberately NOT identical; fingerprint over ids, deps and attributes"
              + ("" if a.durations == "round" else " and durations") + f" {'matches' if same else 'differs'}")
    else:
        print(f"simulator view (ids, types, dependencies, durations, communication attributes, group table): {'IDENTICAL' if same else 'DIFFERENT'}  [{fa} vs {fb}, {na} nodes]")
    rows = diff(ledger(a.src, a.tp), ledger(a.dst, a.tp))
    md = markdown(rows, st, same, a.size_bits, a.durations)
    print("\n" + md)
    if a.markdown:
        open(a.markdown, "w").write(md + "\n")
    return 0 if (same or lossy) else 1


if __name__ == "__main__":
    sys.exit(main())
