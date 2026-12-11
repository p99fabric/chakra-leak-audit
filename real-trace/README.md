# Real-trace runner (tier R)

`python3 real-trace/run_real.py <file.et | dir> [--truth real-trace/truth/<name>.json] [--tp N]`

Runs the solver on real Chakra files that live on your machine. It reads them in place, never copies them, and writes only the derived result to `real-trace/out/`. Both `out/` and `truth/` are git-ignored, and the runner refuses to write anywhere git does not ignore. Real traces and anything derived from them are not part of this repository.

A truth file is a few lines you write yourself from the run's own metadata: `{"model": "...", "layers": 80, "hidden": 8192, "tp": 16, "microbatches": 32}`. Fields you leave out are not scored.

`--tp N` supplies the tensor-parallel group size for files that carry no process-group sizes. It is a stated assumption and is printed as one.

## Results on the three real sets this was run on (2026-12-11)

| Trace (rank file) | layers | hidden | tp | micro-batches | catalog candidates |
|---|---|---|---|---|---|
| Llama3-70B, TP16 on 2 nodes (32 micro-batches) | right | right | right | right | 2 (one has the wrong kv-head count: the collectives carry no kv heads) |
| GPT-175B, TP32 (needs `--tp 32`; collectives rebuilt from c10d CPU ops) | right | right | right | not scored | 1 |
| Mixtral-8x22B, TP4 x EP8 (MoE) | right | right | right | right | 1 |

Truth is each set's own `chakra_metadata.yaml`. For GPT-175B the yaml says global batch 128 at micro-batch 1 and data-parallel 1, while the trace repeats 32 times, so micro-batches were not scored there; the trace and yaml disagree and the runner reports what the file shows.

After the hidden-size change (2026-12-11) all three read hidden size exactly, from the embedding weight's shape in the file.

## What this does and does not show

- These three sets are the traces the grammar was first read from (Llama and Mixtral) or inspected before (GPT), so this is a check that the solver runs on real `.et` files and reaches the same answers, not a blind result. The blind result is the held-out dry-run set in `blind-test/RESULTS.md`.
- The GPT-175B trace needed two changes made after the held-out freeze: reading collectives from c10d CPU ops, and the reduce-scatter count when the embedding is all-reduced. With them the solver reads 10 recomputed layers and its all-gather count agrees (599 against 599). The held-out and dev scores were re-run afterwards and did not change.
- One rank per set was solved in full. Cross-rank agreement is checked only when several files are given (`--max-ranks`).
- Not run: any trace from a framework or layout outside these three (pipeline, FSDP from a real run, DeepSpeed).
