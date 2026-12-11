# Draft notes (remove before anything is published)

Created 2026-12-11 as a local repo with no remote. Nothing here is published or pushed.

Structure follows the owner's instruction: the repo is about finding model architecture from Chakra traces, then a short section on what weft is, air-gapped weft, and a link to weftinfra.com. Nothing else.

## Owner decisions (yours, not assumed)

1. Repo name: the owner created https://github.com/p99fabric/chakra-leak-audit.git (empty when checked). The local clone is added as `origin`; nothing has been pushed. The README title is still a placeholder.
2. License for the repo and any code in it.
3. Whether and when to publish.
4. Whether to tell the MLCommons Chakra working group first (a courtesy, not a requirement).
5. Whether the tool ships in the first release or the repo starts as analysis plus the blind test.
6. Wording of the weft sections and the disclosure line.

## To recheck before anyone relies on the text

- The Llama and Mixtral numbers were derived in earlier work in a separate repository (`scripts/chakra_graph.py`, `chakra_period.py`, `workload_gen.py`, `scripts/data/mixtral_rank3_events.json`). They match the public configurations. The trace files are not in this repo and their redistribution rights are unknown.
- The Mixtral "3,177 of 3,180" figure compares the trace with a generator that was itself decoded from that trace, so it shows the structure is recoverable, not that a blind tool would get it right. The blind test is the real check.
- Steps 7 and 8 of the table (expert structure, kernel names and durations) are stated more loosely than steps 1 to 6; the tool has not been written to confirm them.
- "Fabric simulator runs in our cloud today" is from one local checkout of the weft repo, which may be stale. Notes from other sessions say the runtime moved between providers.
- weftinfra.com was not opened or checked. The README says nothing about what is on it.
- "weft bundles 67 model definitions": from project notes, not recounted.

## Rules kept

- No tool or AI attribution anywhere in this repo.
- No real traces, customer data or secrets.
- Claims carry a status: built, prototype or planned.

## Corrections made 2026-12-11

- Vocabulary is not recoverable from collectives (logits are never communicated). In the Llama analysis it came from the input shape of `aten::embedding` (shard 8,064), which the graph reader keeps. README now says so.
- With tensor parallelism and sequence parallelism alone, collectives fix only layers, hidden size and tokens per micro-batch (plus dtype and group sizes). Feed-forward width, heads, grouped-query ratio and vocabulary need the data-parallel gradient buffer, op shapes or a catalog prior.


## Status 2026-12-11
- Solver built and scored: dev 11 cases, held-out 16 (frozen at e87584d, scored once; misses in blind-test/RESULTS.md), real-trace runner on three real sets (d909f49). Nothing pushed.
- Open: fp32-vs-bf16 hidden size should be reported as ambiguous (post-hoc; needs a fresh held-out set to score); grouped FSDP units read as layers; vocab only with embedding shape; pipeline, DeepSpeed, NeMo variants untested; README title still "working title"; local dir is trace-leak-audit, repo is chakra-leak-audit.
- Owner decisions still open: licence, whether/when to publish, Chakra WG heads-up.
