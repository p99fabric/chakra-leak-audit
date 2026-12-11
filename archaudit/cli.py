import argparse, json, sys
from . import events, solver, report


def _shape(a, r):
    from . import shapes
    v = lambda d, k: ((r.get(d) or {}).get(k) or {}).get("value")
    return shapes.derive(shapes.scan(a.trace), v("layout", "tp") or a.tp or 1, v("fields", "tokens_per_microbatch"), v("layout", "recompute_layers") or 0, v("fields", "layers"), v("layout", "microbatches"))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="archaudit", description="Read the model architecture out of a Chakra execution trace.")
    ap.add_argument("trace", help="a Chakra .et file (one rank) or a trace-events/1 JSON file")
    ap.add_argument("--tp", type=int, help="tensor-parallel size, when the file has no process-group table")
    ap.add_argument("--exposure", action="store_true", help="also list what else the file gives away (framework, optimizer, capture time, GPU and interconnect class) and what it does not")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    tr = events.load(a.trace)
    if a.tp:
        tr.events = [(k, b, a.tp if (g in (0, None) and k != 'SEND' and k != 'RECV') else g) for k, b, g in tr.events]
        tr.notes.append(f'group size {a.tp} assumed for collectives that carry none (--tp {a.tp}); a stated assumption, not read from the file')
    r = solver.solve(tr)
    from . import catalog
    if a.exposure:
        r = solver.solve(tr, catalog.load())
    print(json.dumps(r, indent=1) if a.json else report.render(r))
    if a.exposure:
        from . import exposure
        scan = exposure.scan_file(a.trace) if a.trace.endswith(".et") else None
        print("\nWhat this file gives away\n" + exposure.render(exposure.build(r, scan, _shape(a, r) if a.trace.endswith(".et") else None)))


if __name__ == "__main__":
    main()
