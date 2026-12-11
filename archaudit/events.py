"""Trace input. Two formats: a compact JSON event list (trace-events/1) and Chakra .et files.

An event is (kind, per-rank input bytes, group size). Kinds: ALLGATHER, REDUCESCATTER, ALLREDUCE, BROADCAST, ALLTOALL, SEND, RECV.
"""
import ast, json, os
from dataclasses import dataclass, field

KINDS = ("ALLGATHER", "REDUCESCATTER", "ALLREDUCE", "BROADCAST", "ALLTOALL", "SEND", "RECV")
_ALIAS = {"ALL_GATHER": "ALLGATHER", "REDUCE_SCATTER": "REDUCESCATTER", "REDUCE_SCATTER_BLOCK": "REDUCESCATTER", "ALL_REDUCE": "ALLREDUCE",
          "ALL_TO_ALL": "ALLTOALL", "ALLGATHER": "ALLGATHER", "REDUCESCATTER": "REDUCESCATTER", "ALLREDUCE": "ALLREDUCE", "ALLTOALL": "ALLTOALL",
          "BROADCAST": "BROADCAST", "SEND": "SEND", "RECV": "RECV"}
# Chakra comm_type numbering (ChakraProtoMsg CollectiveCommType)
_COMM_TYPE = {0: "ALLREDUCE", 2: "ALLGATHER", 5: "BROADCAST", 6: "ALLTOALL", 7: "REDUCESCATTER", 8: "REDUCESCATTER"}


@dataclass
class Trace:
    events: list                                   # [(kind, bytes, group_size)]
    world: int = None
    rank: int = None
    source: str = ""
    shapes: dict = field(default_factory=dict)     # e.g. {"embedding": [rows, cols]} when the file carries op input shapes
    notes: list = field(default_factory=list)


def norm_kind(k):
    k = str(k).upper().replace("-", "_")
    if k not in _ALIAS:
        raise ValueError(f"unknown collective kind {k!r}")
    return _ALIAS[k]


def from_json(path):
    d = json.load(open(path))
    if isinstance(d, dict) and "events" in d:
        ev = d["events"]
        world, rank, src = d.get("world"), d.get("rank"), d.get("source", "")
    else:
        ev, world, rank, src = d, None, None, ""
    out = []
    for e in ev:
        if isinstance(e, dict):
            out.append((norm_kind(e["kind"]), int(e["bytes"]), int(e.get("group_size", e.get("group", 0)) or 0)))
        else:
            out.append((norm_kind(e[0]), int(e[1]), int(e[2]) if len(e) > 2 else 0))
    return Trace(out, world, rank, src or os.path.basename(path))


def _embedding_shape(path):
    """The input shape of the first aten::embedding node, if the file records it (the weight is the first input)."""
    from .vendor import chakra_et as CE
    try:
        for msg in CE.read_messages(path):
            name, inputs = b"", None
            for f, w, v in CE.fields(msg):
                if f == 2:
                    name = v
                elif f == 8:
                    inputs = v
            if name == b"aten::embedding" and inputs is not None:
                for ff, ww, vv in CE.fields(inputs):
                    if ff == 2:
                        shapes = ast.literal_eval(vv.decode(errors="replace"))
                        if shapes and isinstance(shapes[0], (list, tuple)) and len(shapes[0]) == 2:
                            return [int(shapes[0][0]), int(shapes[0][1])]
                        return None
    except Exception:
        return None
    return None


def from_et(path):
    """One rank's Chakra .et file (protobuf). Collectives with their size and process-group size, in node order."""
    from .vendor import chakra_et as CE
    s = CE.summarize(path)
    sizes = {}
    for g in (s.get("process_groups") or []):
        n = len(g["ranks"]) if g.get("ranks") else g.get("group_size")
        if n:
            sizes[str(g.get("pg_name"))] = int(n)
    notes, out = [], []
    for e in s["events"]:
        if e["kind"] == "coll":
            kind = _COMM_TYPE.get(e.get("comm_type"))
            if kind is None:
                notes.append(f"collective type {e.get('comm_type')} not understood; skipped")
                continue
        elif e["kind"] == "send":
            kind = "SEND"
        else:
            kind = "RECV"
        gs = sizes.get(str(e.get("pg")), 0)
        out.append((kind, int(e.get("bytes") or 0), gs))
    tr = Trace(out, None, None, os.path.basename(path), notes=notes)
    shp = _embedding_shape(path)
    if shp:
        tr.shapes["embedding"] = shp
    if not any(g for _, _, g in out):
        tr.notes.append("no process-group sizes found in the file; group sizes unknown")
    return tr


def load(path):
    if path.endswith(".json"):
        return from_json(path)
    return from_et(path)
