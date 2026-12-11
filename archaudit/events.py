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
    pp: int = None                                 # pipeline-parallel size, when the caller knows it (a process-group table or the user); not read from collectives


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
    tr = Trace(out, world, rank, src or os.path.basename(path))
    if isinstance(d, dict) and d.get("assumed_pp"):
        tr.pp = int(d["assumed_pp"])
    return tr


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
    if not out:
        return from_c10d(path)
    tr = Trace(out, None, None, os.path.basename(path), notes=notes)
    shp = _embedding_shape(path)
    if shp:
        tr.shapes["embedding"] = shp
    if not any(g for _, _, g in out):
        tr.notes.append("no process-group sizes found in the file; group sizes unknown")
    return tr


_C10D = {"c10d::_allgather_base_": "ALLGATHER", "c10d::_reduce_scatter_base_": "REDUCESCATTER", "c10d::allreduce_": "ALLREDUCE",
         "c10d::broadcast_": "BROADCAST", "c10d::allgather_": "ALLGATHER", "c10d::reduce_scatter_": "REDUCESCATTER"}
_DT = {"c10::BFloat16": 2, "c10::Half": 2, "float": 4, "c10::Float": 4, "double": 8, "long": 8, "int": 4, "c10::Long": 8, "c10::Int": 4}


def from_c10d(path):
    """Some files record collectives only as c10d CPU ops: no communication nodes, no comm_size, no process-group sizes.
    The bytes are rebuilt from the input tensor's shape and dtype (for all-gather and reduce-scatter the input is the second tensor of the pair,
    the full tensor for reduce-scatter). Group sizes are unknown (0) and must be supplied by the caller."""
    import re
    from .vendor import chakra_et as CE
    out = []
    for msg in CE.read_messages(path):
        d = {k: v for k, w, v in CE.fields(msg) if k in (2, 8)}
        nm = d.get(2, b"")
        if not isinstance(nm, (bytes, bytearray)):
            continue
        nm = bytes(nm).decode("latin1")
        if nm not in _C10D:
            continue
        sub = {k: v for k, w, v in CE.fields(d.get(8, b""))}
        shapes = bytes(sub.get(2, b"")).decode("latin1")
        types = bytes(sub.get(3, b"")).decode("latin1")
        m = re.match(r"\[\[([^\]]*)\](?:, \[([^\]]*)\])?", shapes)
        tm = re.findall(r"Tensor\(([^)]*)\)", types)
        kind = _C10D[nm]
        dims_txt = m.group(2) if (m and m.group(2) is not None and kind in ("ALLGATHER", "REDUCESCATTER")) else (m.group(1) if m else "")
        n = 1
        for x in re.findall(r"\d+", dims_txt):
            n *= int(x)
        dt = tm[1] if len(tm) > 1 and kind in ("ALLGATHER", "REDUCESCATTER") else (tm[0] if tm else "")
        out.append((kind, n * _DT.get(dt, 2), 0))
    tr = Trace(out, None, None, os.path.basename(path))
    tr.notes.append("collectives were rebuilt from c10d CPU ops (tensor shape x dtype); the file has no communication nodes and no process-group sizes")
    shp = _embedding_shape(path)
    if shp:
        tr.shapes["embedding"] = shp
    return tr


def load(path):
    if path.endswith(".json"):
        return from_json(path)
    return from_et(path)
