# What does a Chakra trace give away? (working title)

DRAFT. Not published. Names, license and wording are open (see `DRAFT_NOTES.md`).

A Chakra execution trace is a record of one training run: what each GPU computed, which collectives it joined, how big the messages were, and in what order. People share traces so that simulators and benchmarks can use them. This repo shows that **the trace gives away the model's architecture**, how to measure how much, and what you can do about it.

Status of each part of this repo is marked `built`, `prototype` or `planned`. Anything marked `planned` does not exist yet.

## 1. What leaks

Message sizes and collective counts are physics. A model with hidden size `h`, `L` layers and sequence length `s` moves a predictable number of bytes per layer, so the trace can be solved backwards.

A worked example on the public Llama-3 70B model, from a 16-rank trace (tensor parallel 16, sequence parallel), done by hand: `prototype`

| Fact recovered | From | Value |
|---|---|---|
| Layers | 161 reduce-scatters per micro-batch = 2 x layers + 1 | 80 |
| Hidden size | a 128 MiB reduce-scatter = sequence 8,192 x hidden x 2 bytes | 8,192 |
| Vocabulary | the output-layer message, shard 8,064 x 16 ranks | 129,024 |
| Micro-batches | repetitions of the repeating block | 32 |
| Norm parameter count | the closing all-reduce, (2 x layers x hidden + hidden) x 4 bytes | matches to the byte |

None of this needs the weights, the data or the source code. Hashing kernel and module names does not help, because the sizes and counts remain. Bucketing sizes helps only if the buckets are coarse enough to blur the dimensions, which also removes what the trace was shared for.

What is harder to read, and where the trace stays ambiguous: how the parameters split between attention and the feed-forward layer when grouped-query attention is in play, and expert counts in mixture-of-experts models. The tool (below) says which fields are exact, derived or ambiguous.

The `planned` tool in this repo takes a trace and outputs a ranked list of likely architectures, each field marked exact, derived or ambiguous, scored against a catalog of public models. It is checked with a blind test on traces from public models only. `planned`

## 2. Defenses that need no product

| Defense | What it protects | What it costs |
|---|---|---|
| Generate the workload from a config instead of capturing a trace | nothing real is measured, nothing real is shared | the trace is an estimate, and calibration needs real data |
| Share ranges, not values | hidden size, layers, micro-batches | answers get wider |
| Share only the system side (hardware options, fabric) | the model entirely | questions that need the model cannot be answered |
| Keep the analysis local | everything | you run the tool yourself |
| Do not share traces of proprietary models | everything | traces cannot be pooled |

If you only need to know how a fabric behaves, you can usually describe the traffic pattern (a ring over N nodes, an all-to-all over M) with placeholder sizes. The fabric's behavior under that traffic depends on layout, placement and topology, not on the model. In our checks the data-parallel contention factors were the same at 1, 4 and 16 GiB buffers. `prototype`: this covers only the data-parallel term, open-loop traffic, and a description of the fabric that may itself be sensitive.

## 3. Air-gapped weft

Disclosure: the authors also develop weft, a layout and capacity prediction tool. This section describes one way to use it that keeps a model private. Everything above stands without it.

The idea: move the tool to the data. Nothing about the model leaves the customer's machines.

What exists today, checked against the weft repo as of this draft:

| Piece | Status |
|---|---|
| Prediction model (layout, memory, step-time ranges) runs locally | `built` |
| Per-user calibration from a measured step, local | `built` |
| Fast layout sweeps over a range of model dimensions | `built` as a search; an envelope output over ranges is `planned` |
| Fabric simulator (network, contention) | `built`, but it runs in our cloud today |
| Local backend for the fabric simulator (runs on the customer's own cluster) | `planned` |
| Offline licence (signed file, no network check) | `planned`; the current check is a stand-in and is not enforced |
| Proof of no network use (a test that fails if anything connects) | `planned` |
| Leak report: lists what an observer could infer from a file | `planned` |
| Fabric profile: model-independent contention factors for a customer's fabric | `prototype` (data-parallel term only) |

What air-gapped operation does not give you:

- It does not hide anything from your own staff.
- It does not hide what the results themselves reveal if you share them.
- It does not remove the need to trust the binary. Treat it as untrusted until you have checked it (section 4).
- We cannot see your runs, so we cannot debug them or learn from them. Support would work through a diagnostic command that writes a redacted bundle you choose to send. `planned`
- Nothing is validated against your hardware. Predictions are model outputs with the evidence tier printed on each figure.

## 4. Check any tool's claim, including ours

A tool that says "nothing leaves your machine" should survive this:

1. Run it with networking disabled. For example, in a container with `--network none`, or on Linux with `unshare -n`. If it needs the network to produce an answer, it is not offline.
2. Watch the connections while it runs on a machine where networking is on (a packet capture or your firewall logs). Look for any destination you did not choose.
3. Read the licence check. A key that is verified with a local signature does not need the network; one that calls a server does.
4. Build from source if the source is available, and compare the binary you were given with your build.
5. Ask what is written to disk and where, including logs and caches.

These are examples to adapt to your environment, not a certified procedure.

## 5. What this repo will contain

- `docs/` the analysis above, with the derivations. `planned`
- `audit/` the tool that reads a trace and outputs likely architectures, and the report of what a given file leaks. `planned`
- `blind-test/` traces made from public models, with held-out ground truth and a scoring script. `planned`
- no real customer traces, and no traces whose redistribution rights are unclear.
