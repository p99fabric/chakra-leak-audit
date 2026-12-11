import argparse, json, sys
from . import events, solver, report


def main(argv=None):
    ap = argparse.ArgumentParser(prog="archaudit", description="Read the model architecture out of a Chakra execution trace.")
    ap.add_argument("trace", help="a Chakra .et file (one rank) or a trace-events/1 JSON file")
    ap.add_argument("--tp", type=int, help="tensor-parallel size, when the file has no process-group table")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    tr = events.load(a.trace)
    if a.tp:
        tr.events = [(k, b, a.tp if (g in (0, None) and k != 'SEND' and k != 'RECV') else g) for k, b, g in tr.events]
        tr.notes.append(f'group size {a.tp} assumed for collectives that carry none (--tp {a.tp}); a stated assumption, not read from the file')
    r = solver.solve(tr)
    print(json.dumps(r, indent=1) if a.json else report.render(r))


if __name__ == "__main__":
    main()
