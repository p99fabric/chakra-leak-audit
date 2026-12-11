#!/usr/bin/env python3
"""Reader for Chakra execution traces (.et), the protobuf stream written by `chakra_trace_link`/the PyTorch ET converter.

No dependencies: the file is a sequence of length-delimited protobuf messages (one GlobalMetadata, then one Node per record) and the
subset decoded here is read straight from the wire format. The file is only parsed as data; nothing in it is executed.

  Node:      1 id, 2 name, 3 type, 4 ctrl_deps, 5 data_deps, 6 start_time_micros, 7 duration_micros, 8 inputs, 9 outputs, 10 attr (repeated)
  Attribute: 1 name, then one value field (29 string, 9 uint64/varint ints, 27 bool, ...)
  Node type: 1 METADATA, 2 MEM_LOAD, 3 MEM_STORE, 4 COMP, 5 COMM_SEND, 6 COMM_RECV, 7 COMM_COLL
  comm_type: 0 ALL_REDUCE, 1 REDUCE, 2 ALL_GATHER, 3 GATHER, 4 SCATTER, 5 BROADCAST, 6 ALL_TO_ALL, 7 REDUCE_SCATTER, 8 REDUCE_SCATTER_BLOCK, 9 BARRIER

Library:  read_messages(path), fields(buf), attr(buf), packed_ints(w, v), summarize(path)   (scripts/chakra_graph.py builds on these: the dependency graph)
CLI:      python3 scripts/chakra_et.py summarize <rank.et> [--out summary.json]
          python3 scripts/chakra_et.py peek <rank.et> [N]            first N nodes, human readable

`summarize` keeps what a network replay needs: the communication events in node order (collectives and point-to-point sends/receives, each with its
size in bytes, process group, measured duration, and the GPU compute-kernel time since the previous event), node counts by type, GPU time per stream,
and the process-group table.

Untrusted input: customers upload these files, so the reader parses them as data only (nothing is executed, evaluated or imported from the file), streams
through an mmap instead of loading it, and enforces `Limits` (file size, single-message size, node count, event count, wall time). Anything malformed or over a
limit raises ChakraError with a plain message; it never hangs or allocates without bound.
"""
import ast, json, mmap, os, re, struct, subprocess, sys, threading, time


class ChakraError(ValueError):
    """The file is not a readable Chakra trace, or it exceeds a limit."""


class Limits:
    def __init__(self, max_file_bytes=8 << 30, max_msg_bytes=64 << 20, max_nodes=50_000_000, max_events=2_000_000, max_seconds=1800):
        self.max_file_bytes, self.max_msg_bytes, self.max_nodes, self.max_events, self.max_seconds = max_file_bytes, max_msg_bytes, max_nodes, max_events, max_seconds


DEFAULT_LIMITS = Limits()

COLL_NAMES = {0: "ALL_REDUCE", 1: "REDUCE", 2: "ALL_GATHER", 3: "GATHER", 4: "SCATTER", 5: "BROADCAST", 6: "ALL_TO_ALL",
              7: "REDUCE_SCATTER", 8: "REDUCE_SCATTER_BLOCK", 9: "BARRIER"}
NODE_TYPES = {1: "METADATA", 2: "MEM_LOAD", 3: "MEM_STORE", 4: "COMP", 5: "COMM_SEND", 6: "COMM_RECV", 7: "COMM_COLL"}


def varint(b, i):
    r = 0
    s = 0
    while True:
        c = b[i]
        i += 1
        r |= (c & 0x7F) << s
        if not c & 0x80:
            return r, i
        s += 7
        if s > 70:
            raise ValueError("varint too long")


def fields(b):
    """Decode one message into [(field_no, wire_type, value)]; length-delimited values stay bytes."""
    i, n, out = 0, len(b), []
    while i < n:
        tag, i = varint(b, i)
        f, w = tag >> 3, tag & 7
        if w == 0:
            v, i = varint(b, i)
        elif w == 1:
            v = bytes(b[i:i + 8]); i += 8
        elif w == 2:
            l, i = varint(b, i)
            if i + l > n:
                raise ValueError("truncated field")
            v = bytes(b[i:i + l]); i += l
        elif w == 5:
            v = bytes(b[i:i + 4]); i += 4
        else:
            raise ValueError(f"unsupported wire type {w}")
        out.append((f, w, v))
    return out


NCCL_ALGO_PROTO = re.compile(r"_(RING|TREE|COLLNET_DIRECT|COLLNET_CHAIN|NVLS_TREE|NVLS|PAT)_(LL128|LL|SIMPLE)")


def nccl_algo_proto(name):
    """(algorithm, protocol) from an NCCL kernel name, or (None, None).

    The PROTOCOL is only meaningful in the pre-2.19 naming (`ncclKernel_AllReduce_RING_LL_Sum_f32`: one kernel per algorithm and protocol). NCCL 2.19 and later name the
    specialized ENTRY kernel, `ncclDevKernel_AllGather_RING_LL(...)`: src/device/generate.py `best_kernel` maps EVERY AllGather/Broadcast to (RING, LL) and every
    AllReduce/ReduceScatter to (TREE or RING, LL), whatever protocol runs (checked against the source of 2.19.1 and 2.23.4); the protocol is chosen per work batch through a
    dispatch table the name does not show. So for an entry kernel named LL the algorithm is returned (TREE versus RING is real for all-reduce) and the protocol is None: the trace
    does not say it. A `ncclDevKernel_` name with any OTHER protocol (SIMPLE, LL128) cannot come from a default build, so it proves a build with exact kernel names
    (NCCL_EXACT_KERNEL_NAMES=1), whose names do carry the protocol: it is returned, and resolve_exact_names() then reads the LL names of that trace as real LL too."""
    nm = name if isinstance(name, str) else name.decode(errors="replace")
    m = NCCL_ALGO_PROTO.search(nm)
    if not m:
        return (None, None)
    if "ncclDevKernel_" in nm and m.group(2) == "LL":
        return (m.group(1), None)
    return (m.group(1), m.group(2))


def entry_kernel(name):
    """True for a NCCL >= 2.19 specialized entry kernel named LL, whose name does not tell the wire protocol (a default build always names it LL)."""
    nm = name if isinstance(name, str) else name.decode(errors="replace")
    m = NCCL_ALGO_PROTO.search(nm)
    return "ncclDevKernel_" in nm and bool(m) and m.group(2) == "LL"


def resolve_exact_names(events):
    """True when this trace's `ncclDevKernel_` names carry the protocol: some name says SIMPLE or LL128, which a default build never emits (it always says LL). Then the LL names are
    real LL, so they are no longer 'unknown'. With every name LL (the 16-rank Llama 3 trace) nothing changes: the protocol stays unknown, because a default build and an exact-name
    build forced to LL look the same."""
    exact = any(e.get("proto") and "ncclDevKernel_" in (e.get("name") or "") for e in events)
    if exact:
        for e in events:
            if e.get("entry_kernel"):
                e["proto"], e["entry_kernel"] = "LL", False
    return exact


def packed_ints(w, v):
    """Decode a repeated integer field. protobuf stores `repeated uint64` PACKED: one length-delimited blob of varints (wire type 2); a lone varint (wire type 0)
    is also legal. Node.ctrl_deps (4) and Node.data_deps (5) are such fields: treating them as plain values (as an early version of this reader did) makes every
    dependency list look empty or garbled."""
    if w == 0:
        return [v]
    out, i = [], 0
    while i < len(v):
        x, i = varint(v, i)
        out.append(x)
    return out


def _signed64(v):
    return v - (1 << 64) if v >= (1 << 63) else v


def _zigzag(v):
    return (v >> 1) ^ -(v & 1)


def _scalar(f, w, v):
    """One AttributeProto value field (et_def.proto: the `value` oneof, fields 3..32) as a Python value. Negative int32/int64 arrive as 64-bit two's complement, sint as zigzag,
    fixed and floating point as little-endian bytes: all are decoded here. A field this does not know stays what it was (int or bytes)."""
    try:
        if w == 0:
            if f in (7, 9):
                return _signed64(v)                       # int32 / int64
            if f in (15, 17):
                return _zigzag(v)                         # sint32 / sint64
            return v                                      # uint32 / uint64 / bool
        if w == 1 and len(v) == 8:
            return {3: lambda b: struct.unpack("<d", b)[0], 21: lambda b: struct.unpack("<Q", b)[0], 25: lambda b: struct.unpack("<q", b)[0]}.get(f, lambda b: b)(v)
        if w == 5 and len(v) == 4:
            return {5: lambda b: struct.unpack("<f", b)[0], 19: lambda b: struct.unpack("<I", b)[0], 23: lambda b: struct.unpack("<i", b)[0]}.get(f, lambda b: b)(v)
        if w == 2:
            if f == 29:
                return v.decode(errors="replace")
            if f % 2 == 0 and 4 <= f <= 32:
                return _list(f, v)
    except (struct.error, ValueError, IndexError):
        pass
    return v


def _list(f, wrapper):
    """A list value: the wrapper message holds `values` (field 1), packed for numbers and repeated for strings and bytes."""
    out = []
    for ff, ww, vv in fields(wrapper):
        if ff != 1:
            continue
        if f == 30:
            out.append(vv.decode(errors="replace")); continue
        if f == 32:
            out.append(vv); continue
        if ww == 2:                                       # packed
            if f in (4, 22, 26):
                n = len(vv) // 8
                out += list(struct.unpack("<%d%s" % (n, {4: "d", 22: "Q", 26: "q"}[f]), vv[:n * 8]))
            elif f in (6, 20, 24):
                n = len(vv) // 4
                out += list(struct.unpack("<%d%s" % (n, {6: "f", 20: "I", 24: "i"}[f]), vv[:n * 4]))
            else:
                i = 0
                while i < len(vv):
                    x, i = varint(vv, i)
                    out.append(_signed64(x) if f in (8, 10) else _zigzag(x) if f in (16, 18) else x)
        else:
            out.append(_scalar(f - 1, ww, vv))               # an unpacked element: the scalar field number is one below the list's
    return out


def attr(buf):
    """AttributeProto -> (name, value). Values are decoded by their schema type (see _scalar): strings, signed and zigzag integers, floats, bools as 0/1, lists as Python lists;
    the doc string (field 2) is not a value."""
    name, val = None, None
    for f, w, v in fields(buf):
        if f == 1:
            name = v.decode(errors="replace")
        elif f == 2:
            continue
        else:
            val = _scalar(f, w, v)
    return name, val


def read_messages(path, limits=DEFAULT_LIMITS, pos=None):
    """Yield each length-delimited message (bytes), the first being the GlobalMetadata. `pos`, a one-element list, is kept at the byte offset of the message just yielded."""
    size = os.path.getsize(path)
    if size == 0:
        raise ChakraError("the file is empty")
    if size > limits.max_file_bytes:
        raise ChakraError(f"the file is {size >> 20} MB; the limit is {limits.max_file_bytes >> 20} MB")
    with open(path, "rb") as fh:
        mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            n, i = len(mm), 0
            while i < n:
                try:
                    l, j = varint(mm, i)
                except (IndexError, ValueError):
                    raise ChakraError("the file ends in the middle of a record header (truncated or not a Chakra trace)")
                if l > limits.max_msg_bytes:
                    raise ChakraError(f"a record claims {l} bytes (limit {limits.max_msg_bytes}): not a Chakra trace, or corrupted")
                if j + l > n:
                    raise ChakraError("the file ends in the middle of a record (truncated upload?)")
                if pos is not None:
                    pos[0] = i
                yield mm[j:j + l]
                i = j + l
        finally:
            mm.close()


def _process_groups(node_fields):
    """The `## process_group:init ##` node carries the group table as a python-list-of-JSON string in its `inputs` field."""
    for f, w, v in node_fields:
        if f == 8:
            for ff, ww, vv in fields(v):
                if ff == 1:
                    try:
                        parsed = ast.literal_eval(vv.decode(errors="replace"))
                        return json.loads(parsed[0])
                    except Exception:
                        return None
    return None


def _attr_map(attrs, want):
    d = {}
    for a in attrs:
        try:
            k, val = attr(a)
        except (IndexError, ValueError):
            continue
        if k in want:
            d[k] = val
    return d


_WANT = ("is_cpu_op", "stream", "comm_type", "comm_size", "pg_name", "comm_src", "comm_dst", "comm_tag", "comm_priority", "involved_dim")


HERE = os.path.dirname(os.path.abspath(__file__))


def _fast_bin():
    """The Rust reader (chakra-fast/), when built. CHAKRA_FAST=0 turns it off; CHAKRA_FAST=<path> names a binary."""
    p = os.environ.get("CHAKRA_FAST")
    if p == "0":
        return None
    c = p or os.path.join(HERE, "..", "chakra-fast", "target", "release", "chakra-fast")
    return c if os.path.isfile(c) and os.access(c, os.X_OK) else None


def _typed(v):
    """The JSON the Rust reader emits for an attribute value, back to what attr() returns: int, str, bytes or None."""
    return bytes.fromhex(v["b"]) if isinstance(v, dict) else v


def _fast_summarize(path, limits, progress):
    """summarize() through the Rust reader, or None when it is missing or declines the file (anything it does not handle: the Python reader then decides, including the message).
    A limit or a truncated record raises ChakraError with the Python reader's own message."""
    exe = _fast_bin()
    if exe is None:
        return None
    t0 = time.time()
    cmd = [exe, "summarize", path, "--max-file-bytes", str(limits.max_file_bytes), "--max-msg-bytes", str(limits.max_msg_bytes), "--max-nodes", str(limits.max_nodes),
           "--max-events", str(limits.max_events), "--max-seconds", str(limits.max_seconds)]
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except OSError:
        return None
    err = []

    def drain():
        for line in proc.stderr:
            t = line.decode(errors="replace").rstrip("\n")
            if t.startswith("P ") and progress:
                try:
                    n, e, off, g = (int(x) for x in t[2:].split())
                    progress(n, e, off, g)
                except ValueError:
                    pass
            elif t.startswith("E "):
                err.append(t[2:])

    th = threading.Thread(target=drain, daemon=True)
    th.start()
    out = proc.stdout.read()
    rc = proc.wait()
    th.join(5)
    proc.stdout.close(); proc.stderr.close()
    if rc == 3 and err:
        raise ChakraError(err[0])
    if rc != 0:
        return None
    try:
        d = json.loads(out)
    except ValueError:
        return None
    meta = {_typed(k): _typed(v) for k, v in d["meta"]}
    events = []
    for e in d["events"]:
        nm = bytes.fromhex(e["name"])
        algo, proto = nccl_algo_proto(nm)
        events.append({"id": e["id"], "kind": {7: "coll", 5: "send", 6: "recv"}[e["t"]], "comm_type": _typed(e["ct"]), "bytes": _typed(e["sz"]), "algo": algo, "proto": proto,
                       "entry_kernel": entry_kernel(nm), "pg": _typed(e["pg"]), "dur_us": e["dur"], "comp_us_by_stream": {_typed(k): v for k, v in e["acc"]}, "kernels": e["k"],
                       "src": _typed(e["src"]), "dst": _typed(e["dst"]), "tag": _typed(e["tag"]), "stream": _typed(e["st"]), "name": nm[:60].decode(errors="replace"),
                       "dims": None, "start_us": e.get("start")})
    groups = None
    for raw in d["process_group_candidates"]:                 # _process_groups: a python list of one JSON string; the first table that parses wins
        try:
            groups = json.loads(ast.literal_eval(raw)[0])
            break
        except Exception:
            continue
    return {"path": path, "meta": meta, "node_counts": {NODE_TYPES.get(k, k): v for k, v in d["node_counts"]}, "events": events, "names_exact": resolve_exact_names(events),
            "gpu_stream_us": {_typed(k): v for k, v in d["gpu_stream_us"]}, "gpu_attr_present": d["gpu_attr_present"], "process_groups": groups, "parse_s": round(time.time() - t0, 1)}


def summarize(path, limits=DEFAULT_LIMITS, progress=None):
    """One pass over a trace. Events are the communication nodes in node order; `comp_us`/`kernels` count the GPU kernels (COMP nodes with is_cpu_op == 0)
    since the previous event, and `gpu_stream_us` splits the GPU time by stream so a caller can choose which streams are compute.
    Uses the Rust reader (chakra-fast/) when it is built and falls back to this one for anything it declines; CHAKRA_FAST=0 forces this reader."""
    kind, _detail = sniff(path)
    if kind == "chakra_json":
        return _summarize_chakra_json(path, limits)
    if kind != "chakra_et":
        raise ChakraError(EXPLAIN[kind])
    fast = _fast_summarize(path, limits, progress)
    if fast is not None:
        return fast
    t0 = time.time()
    counts, events, groups, meta = {}, [], None, {}
    acc, nk = {}, 0                            # GPU kernel time by stream since the last event
    gpu_stream_us, saw_cpu_attr, total = {}, False, 0
    first = True
    pos = [0] if progress else None
    try:
        for msg in read_messages(path, limits, pos):
            if first:
                first = False
                for f, w, v in fields(msg):
                    if f == 2:
                        k, val = attr(v)
                        meta[k] = val
                continue
            total += 1
            if total > limits.max_nodes:
                raise ChakraError(f"more than {limits.max_nodes} nodes")
            if (total & 0xFFFF) == 0:
                if time.time() - t0 > limits.max_seconds:
                    raise ChakraError(f"parsing took longer than {limits.max_seconds} s")
                if progress:
                    progress(total, len(events), pos[0], sum(gpu_stream_us.values()))
            nid = typ = dur = 0
            start = None
            name = b""
            attrs = []
            fl = fields(msg)
            for f, w, v in fl:
                if f == 1: nid = v
                elif f == 2: name = v
                elif f == 3: typ = v
                elif f == 6: start = v
                elif f == 7: dur = v
                elif f == 10: attrs.append(v)
            counts[typ] = counts.get(typ, 0) + 1
            if typ == 1 and groups is None and name.startswith(b"## process_group:init"):
                groups = _process_groups(fl)
            if typ == 4:
                ad = _attr_map(attrs, ("is_cpu_op", "stream"))
                if "is_cpu_op" in ad:
                    saw_cpu_attr = True
                if ad.get("is_cpu_op") == 0:             # a GPU kernel
                    st = ad.get("stream")
                    acc[st] = acc.get(st, 0) + dur
                    gpu_stream_us[st] = gpu_stream_us.get(st, 0) + dur
                    nk += 1
            elif typ in (5, 6, 7):
                ad = _attr_map(attrs, _WANT)
                if len(events) >= limits.max_events:
                    raise ChakraError(f"more than {limits.max_events} communication events")
                algo, proto = nccl_algo_proto(name)
                events.append({"id": nid, "kind": {7: "coll", 5: "send", 6: "recv"}[typ], "comm_type": ad.get("comm_type"), "bytes": ad.get("comm_size"), "algo": algo, "proto": proto, "entry_kernel": entry_kernel(name),
                               "pg": ad.get("pg_name"), "dur_us": dur, "comp_us_by_stream": acc, "kernels": nk,
                               "src": ad.get("comm_src"), "dst": ad.get("comm_dst"), "tag": ad.get("comm_tag"), "stream": ad.get("stream"), "name": name[:60].decode(errors="replace"),
                               "dims": ad.get("involved_dim"), "start_us": start})
                acc, nk = {}, 0
    except ChakraError:
        raise
    except (IndexError, ValueError, UnicodeError) as e:
        raise ChakraError(f"malformed trace after {total} nodes: {e}")
    if first:
        raise ChakraError("no records found")
    return {"path": path, "meta": meta, "node_counts": {NODE_TYPES.get(k, k): v for k, v in counts.items()}, "events": events, "names_exact": resolve_exact_names(events),
            "gpu_stream_us": gpu_stream_us, "gpu_attr_present": saw_cpu_attr, "process_groups": groups, "parse_s": round(time.time() - t0, 1)}


# ---- what kind of file is this?  (a customer who uploads the wrong thing should be told what it is and what to do, not "unsupported wire type 3")
EXPLAIN = {
    "pytorch_et_json": "This is a PyTorch execution trace (host JSON), the input to Chakra's converter, not a Chakra trace. It lists the host-side operators but no GPU time, and its collectives "
                       "are only c10d calls. Link it with the matching Kineto device trace (`chakra_trace_link`) and convert it (`chakra_converter PyTorch`), then upload the .et files.",
    "kineto_json": "This is a PyTorch profiler (Kineto) device trace, an input to `chakra_trace_link`, not a Chakra trace. Link it with the host execution trace, convert it with "
                   "`chakra_converter PyTorch`, and upload the resulting .et files.",
    "json_unknown": "This is a JSON file, but not a Chakra JSON trace (no `workload_graph`), a PyTorch execution trace or a Kineto trace. Upload Chakra .et files.",
    "gzip": "This file is gzip-compressed. Upload the extracted .et files, or a .zip of them.",
    "tar": "This is a tar archive. Upload a .zip of the .et files, or the extracted .et files.",
    "zip": "This is a zip archive. Pass the .et files inside it (the upload screen unpacks a zip for you).",
}


def sniff(path):
    """-> (kind, detail). kind is one of chakra_et, chakra_json, pytorch_et_json, kineto_json, json_unknown, gzip, tar, zip. Looks at the first 64 KB only."""
    with open(path, "rb") as fh:
        head = fh.read(65536)
    if head[:2] == b"\x1f\x8b":
        return ("gzip", "")
    if head[:4] == b"PK\x03\x04":
        return ("zip", "")
    if head[257:262] == b"ustar":
        return ("tar", "")
    t = head.lstrip()
    if t[:1] in (b"{", b"[") and re.match(rb'[\[{]\s*["{\[\]]', t):          # a protobuf record starts with a length byte then a tag, never with a quote
        text = t.decode("utf-8", "replace")
        if '"workload_graph"' in text:
            return ("chakra_json", "")
        if '"traceEvents"' in text or ('"schemaVersion"' in text and '"deviceProperties"' in text):
            return ("kineto_json", "")
        if '"nodes"' in text and '"schema"' in text:
            m = re.search(r'"schema"\s*:\s*"([^"]+)"', text)
            return ("pytorch_et_json", m.group(1) if m else "")
        return ("json_unknown", "")
    return ("chakra_et", "")


_NODE_TYPE_NAMES = {"METADATA_NODE": 1, "MEM_LOAD_NODE": 2, "MEM_STORE_NODE": 3, "COMP_NODE": 4, "COMM_SEND_NODE": 5, "COMM_RECV_NODE": 6, "COMM_COLL_NODE": 7}
_NCCL_COLL = re.compile(r"^nccl(?:Dev)?Kernel_(AllReduce|AllGather|ReduceScatter|Broadcast|Reduce|AllToAll)_")
_NCCL_COMM_TYPE = {"AllReduce": 0, "Reduce": 1, "AllGather": 2, "Broadcast": 5, "AllToAll": 6, "ReduceScatter": 7}
MAX_JSON_BYTES = 512 << 20


def _summarize_chakra_json(path, limits):
    """A Chakra trace written as JSON (`workload_graph`, keys Id/Name/NodeType/ctrlDeps/data_deps/runtime/is_cpu_op). The same summary as the protobuf reader gives. This dialect
    usually has no comm_size or process group, only the kernel names: the type is inferred from an NCCL kernel name, the size stays None (the converter says so)."""
    t0 = time.time()
    size = os.path.getsize(path)
    if size > min(limits.max_file_bytes, MAX_JSON_BYTES):
        raise ChakraError(f"the JSON trace is {size >> 20} MB; JSON traces over {min(limits.max_file_bytes, MAX_JSON_BYTES) >> 20} MB are not read (convert it to a .et file)")
    try:
        with open(path, "rb") as fh:
            data = json.load(fh)
    except (ValueError, UnicodeError) as e:
        raise ChakraError(f"malformed JSON trace: {e}")
    graph = data.get("workload_graph") if isinstance(data, dict) else None
    if not isinstance(graph, list):
        raise ChakraError("malformed JSON trace: `workload_graph` is not a list")
    meta = {k: v for k, v in data.items() if k != "workload_graph"}
    counts, events, acc, nk, gpu_stream_us, saw = {}, [], {}, 0, {}, False
    for node in graph:
        if not isinstance(node, dict):
            raise ChakraError("malformed JSON trace: a node is not an object")
        typ = node.get("NodeType")
        typ = _NODE_TYPE_NAMES.get(typ, typ) if isinstance(typ, str) else typ
        if not isinstance(typ, int):
            raise ChakraError(f"malformed JSON trace: node {node.get('Id')!r} has no usable NodeType")
        name = str(node.get("Name", ""))
        dur = int(node.get("runtime") or 0)
        counts[typ] = counts.get(typ, 0) + 1
        if len(counts) and sum(counts.values()) > limits.max_nodes:
            raise ChakraError(f"more than {limits.max_nodes} nodes")
        if typ == 4:
            if "is_cpu_op" in node:
                saw = True
            if node.get("is_cpu_op") is False:
                st = node.get("stream")
                acc[st] = acc.get(st, 0) + dur
                gpu_stream_us[st] = gpu_stream_us.get(st, 0) + dur
                nk += 1
        elif typ in (5, 6, 7):
            if len(events) >= limits.max_events:
                raise ChakraError(f"more than {limits.max_events} communication events")
            algo, proto = nccl_algo_proto(name)
            m = _NCCL_COLL.match(name)
            ct = node.get("comm_type")
            if ct is None and m:
                ct = _NCCL_COMM_TYPE.get(m.group(1))
            events.append({"id": node.get("Id", 0), "kind": {7: "coll", 5: "send", 6: "recv"}[typ], "comm_type": ct, "bytes": node.get("comm_size"), "algo": algo, "proto": proto,
                           "entry_kernel": entry_kernel(name), "pg": node.get("pg_name"), "dur_us": dur, "comp_us_by_stream": acc, "kernels": nk, "src": node.get("comm_src"),
                           "dst": node.get("comm_dst"), "tag": node.get("comm_tag"), "stream": node.get("stream"), "name": name[:60], "dims": node.get("involved_dim"),
                           "start_us": node.get("start_time_micros")})
            acc, nk = {}, 0
    if not counts:
        raise ChakraError("no records found")
    return {"path": path, "meta": meta, "node_counts": {NODE_TYPES.get(k, k): v for k, v in counts.items()}, "events": events, "gpu_stream_us": gpu_stream_us, "gpu_attr_present": saw,
            "process_groups": None, "parse_s": round(time.time() - t0, 1), "format": "chakra_json"}


def peek(path, n):
    for k, msg in enumerate(read_messages(path)):
        if k > n:
            break
        if k == 0:
            print("GLOBAL:", {attr(v)[0]: attr(v)[1] for f, w, v in fields(msg) if f == 2})
            continue
        d = {"attrs": {}}
        for f, w, v in fields(msg):
            if f == 1: d["id"] = v
            elif f == 2: d["name"] = v.decode(errors="replace")[:80]
            elif f == 3: d["type"] = NODE_TYPES.get(v, v)
            elif f == 7: d["dur_us"] = v
            elif f == 10:
                a, val = attr(v)
                if a in ("stream", "comm_type", "comm_size", "pg_name"):
                    d["attrs"][a] = val
        print(d)


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] not in ("summarize", "peek"):
        sys.exit(__doc__)
    if sys.argv[1] == "peek":
        peek(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 10)
    else:
        out = None
        if "--out" in sys.argv:
            out = sys.argv[sys.argv.index("--out") + 1]
        s = summarize(sys.argv[2])
        if out:
            with open(out, "w") as fh:
                json.dump(s, fh)
        ev = s["events"]
        print(f"{s['path']}: {sum(s['node_counts'].values())} nodes {s['node_counts']}, {len(ev)} communication events, "
              f"GPU time by stream {({k: round(v / 1e6, 1) for k, v in s['gpu_stream_us'].items()})}, parsed in {s['parse_s']} s")
