"""A scrub profile for Chakra .et files: keep what a network or system simulator reads, drop what only describes the model and the job.

What a simulator needs from a trace: the nodes, their types and dependencies, how long each took, and for every communication node its collective type,
size, process group and (for point to point) source, destination and tag; plus the process-group table (which ranks are in which group).
What it does not need, and what the audit in this repository reads the architecture, the software, the hardware and the training procedure from:
operator and kernel names, operator input shapes and scalar arguments (the `inputs`/`outputs` fields), start timestamps, capture-window metadata, and every
attribute other than the ones listed in ATTR_ALLOW.

`scrub` rewrites a file with only the allowed fields; `sim_fingerprint` hashes what a simulator reads, so a scrubbed file can be shown to be the same trace
to a simulator (same fingerprint) while the audit finds far less in it.

What a scrub cannot remove, because a simulator needs it: collective sizes and their order. Layers, hidden size, tensor-parallel layout, micro-batches and
tokens per step can be read from those alone. Two optional, lossy options reduce that, at a stated cost to the simulation: `size_bits` rounds sizes to that
many significant bits (a power-of-two size is unchanged by it), `durations="round"` keeps two significant digits of every duration.
"""
import ast, hashlib, json, os

from .vendor import chakra_et as CE

# node attributes a simulator reads (everything else is dropped)
ATTR_ALLOW = ("is_cpu_op", "stream", "comm_type", "comm_size", "pg_name", "comm_src", "comm_dst", "comm_tag", "comm_priority", "involved_dim")
META_ATTR_ALLOW = ("schema", "version", "rank")
GROUP_KEYS = ("pg_name", "ranks", "group_size")
TYPE_LABEL = {1: "metadata", 2: "mem_load", 3: "mem_store", 4: "compute", 5: "send", 6: "recv", 7: "collective"}
PG_INIT = b"## process_group:init"

FIELD_LABEL = {2: "operator and kernel names", 6: "start timestamps", 8: "operator inputs (shapes, dtypes, scalar arguments)", 9: "operator outputs"}


def vi(n):
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        out.append(b | (0x80 if n else 0))
        if not n:
            return bytes(out)


def enc(f, w, v):
    t = vi((f << 3) | w)
    if w == 0:
        return t + vi(v)
    if w == 2:
        return t + vi(len(v)) + v
    return t + v                                           # fixed 32 / 64 bit, already bytes


def round_bits(v, bits):
    """Round a positive integer to `bits` significant bits (nearest). A power of two is unchanged."""
    if bits is None or v < (1 << bits):
        return v
    s = v.bit_length() - bits
    return ((v + (1 << (s - 1))) >> s) << s


def round_digits(v, digits=2):
    if v < 10 ** digits:
        return v
    p = 10 ** (len(str(v)) - digits)
    return int(round(v / p)) * p


class Stats:
    def __init__(self):
        self.nodes = 0
        self.bytes_in = 0
        self.bytes_out = 0
        self.dropped = {}                                   # what was removed -> count
        self.notes = []

    def drop(self, what, n=1):
        self.dropped[what] = self.dropped.get(what, 0) + n

    def as_dict(self):
        return {"nodes": self.nodes, "bytes_in": self.bytes_in, "bytes_out": self.bytes_out, "dropped": dict(sorted(self.dropped.items(), key=lambda kv: -kv[1])), "notes": self.notes}


def _scrub_groups(inputs_bytes, st):
    """The process-group table: keep each group's name, member ranks and size; drop descriptions, backend settings and anything else."""
    for f, w, v in CE.fields(inputs_bytes):
        if f != 1:
            continue
        try:
            groups = json.loads(ast.literal_eval(v.decode(errors="replace"))[0])
            slim = [{k: g[k] for k in GROUP_KEYS if k in g} for g in groups]
        except Exception:
            st.notes.append("a process-group table could not be read and was removed")
            return None
        for g in groups:
            st.drop("process-group fields other than name, ranks and size", len(set(g) - set(GROUP_KEYS)))
        return enc(1, 2, repr([json.dumps(slim)]).encode())
    return None


def _scrub_attr(buf, st, size_bits):
    fl = CE.fields(buf)
    name = next((v.decode(errors="replace") for f, w, v in fl if f == 1), None)
    if name not in ATTR_ALLOW:
        st.drop("attribute: " + str(name))
        return None
    if name == "comm_size" and size_bits:
        out = bytearray()
        for f, w, v in fl:
            out += enc(f, w, round_bits(v, size_bits) if (f >= 3 and w == 0) else v)
        return bytes(out)
    return buf


def _scrub_node(msg, st, size_bits, durations):
    fl = CE.fields(msg)
    typ = next((v for f, w, v in fl if f == 3), 0)
    name = next((v for f, w, v in fl if f == 2), b"")
    is_pg = typ == 1 and name.startswith(PG_INIT)
    out = bytearray()
    for f, w, v in fl:
        if f == 2:
            if is_pg:
                out += enc(2, 2, name)
            else:
                out += enc(2, 2, TYPE_LABEL.get(typ, "node").encode())
                st.drop(FIELD_LABEL[2])
        elif f in (1, 3, 4, 5):
            out += enc(f, w, v)
        elif f == 7:
            out += enc(7, 0, round_digits(v) if durations == "round" else v)
        elif f == 8 and is_pg:
            g = _scrub_groups(v, st)
            if g:
                out += enc(8, 2, g)
        elif f == 10:
            a = _scrub_attr(v, st, size_bits)
            if a is not None:
                out += enc(10, 2, a)
        else:
            st.drop(FIELD_LABEL.get(f, f"field {f}"))
    return bytes(out)


def _scrub_meta(msg, st):
    out = bytearray()
    for f, w, v in CE.fields(msg):
        if f == 1:
            out += enc(f, w, v)
        elif f == 2:
            name, _ = CE.attr(v)
            if name in META_ATTR_ALLOW:
                out += enc(2, 2, v)
            else:
                st.drop("capture metadata: " + str(name))
        else:
            st.drop(f"metadata field {f}")
    return bytes(out)


def scrub(src, dst, size_bits=None, durations="keep"):
    """Write a scrubbed copy of one .et file. Returns Stats. Refuses to overwrite its input."""
    if os.path.abspath(src) == os.path.abspath(dst):
        raise ValueError("the output must be a different file from the input")
    if durations not in ("keep", "round"):
        raise ValueError("durations must be 'keep' or 'round'")
    st = Stats()
    st.bytes_in = os.path.getsize(src)
    tmp = dst + ".part"
    with open(tmp, "wb") as fh:
        first = True
        for msg in CE.read_messages(src):
            if first:
                first = False
                m = _scrub_meta(msg, st)
            else:
                st.nodes += 1
                m = _scrub_node(msg, st, size_bits, durations)
            fh.write(vi(len(m)) + m)
    os.replace(tmp, dst)
    st.bytes_out = os.path.getsize(dst)
    return st


def sim_view(path, durations=True):
    """What a simulator reads, one tuple per node: id, type, dependencies, duration, communication attributes; the group table as (name, ranks, size)."""
    first = True
    for msg in CE.read_messages(path):
        if first:
            first = False
            continue
        fl = CE.fields(msg)
        nid = typ = dur = 0
        ctrl, data, attrs, name, inputs = (), (), [], b"", None
        for f, w, v in fl:
            if f == 1: nid = v
            elif f == 2: name = v
            elif f == 3: typ = v
            elif f == 4: ctrl = tuple(CE.packed_ints(w, v))
            elif f == 5: data = tuple(CE.packed_ints(w, v))
            elif f == 7: dur = v
            elif f == 8: inputs = v
            elif f == 10: attrs.append(v)
        extra = None
        if typ == 1 and name.startswith(PG_INIT) and inputs is not None:
            g = _scrub_groups(inputs, Stats())
            extra = g
        ad = CE._attr_map(attrs, ATTR_ALLOW)
        yield (nid, typ, ctrl, data, dur if durations else None, tuple(sorted((k, repr(v)) for k, v in ad.items())), extra)


def sim_fingerprint(path, durations=True):
    h = hashlib.sha256()
    n = 0
    for t in sim_view(path, durations):
        h.update(repr(t).encode())
        n += 1
    return h.hexdigest()[:16], n
