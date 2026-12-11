"""Plain-text report of a solve() result."""


def render(r):
    out = [f"Trace: {r['source']}  ({r['events']} collective events)"]
    out.append("Family: " + (", ".join(r["family"]) or "not recognised"))
    for u in r["unsupported"]:
        out.append("NOT ANALYSED: " + u)
    if r["layout"]:
        out.append("\nLayout")
        for k, v in r["layout"].items():
            out.append(f"  {k:<20} {v.get('value')!s:<8} [{v['status']}]  {v['evidence']}")
    if r["fields"]:
        out.append("\nArchitecture fields")
        for k, v in r["fields"].items():
            val = v.get("value") if v.get("value") is not None else (v.get("values") if v.get("values") is not None else "-")
            out.append(f"  {k:<24} {str(val)[:70]:<70} [{v['status']}]")
            out.append(f"      {v['evidence']}")
    if r["family"]:
        c = r["candidates"]
        out.append(f"\nCatalog: {len(c)} of {r.get('catalog_size', 0)} dense/MoE models are consistent with every recovered field")
        for x in c[:12]:
            out.append("  - " + x["name"] + "  " + str(x["dims"]))
        if len(c) > 12:
            out.append(f"  ... and {len(c) - 12} more")
        if not c:
            out.append("  none: the architecture is not in the catalog (the recovered fields above stand on their own)")
    for n in r["notes"]:
        out.append("note: " + n)
    return "\n".join(out)
