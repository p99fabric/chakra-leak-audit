# Blind-test results

Solver frozen at commit `e87584d` before the held-out set was scored. The held-out set was scored once; nothing in the solver was changed after seeing it.

## What was tested

- **Dev (11 cases)**: Megatron-core 0.20.0 dry runs (8) and torchtitan FSDP2 recordings (3), used while writing the solver.
- **Held-out (16 cases, sealed truth)**: 11 Megatron dry runs and 5 torchtitan runs, with opaque ids. Three of them deliberately repeat a dev stream, so the events cannot tell those models apart. Two are a custom shape and a model that is not in the catalog.
- Both sets come from the same two dry-run generators. They carry the collectives of one rank only: no data-parallel gradient traffic, no pipeline send/receive, no end-of-step tail, no expert or context parallelism. The Megatron dry run is hard-wired to a Llama-style block, so the two GPT-3 cases carry a Llama-style pattern.
- The solver's TP+SP grammar was written from the Llama and Mixtral real traces and from the dev cases. The held-out cases therefore test generalisation across sizes, layouts and models, not across frameworks or against real hardware traces.

## Held-out score (16 cases)

| Field | Right | Wrong | Not answered |
|---|---|---|---|
| layers | 16 | 0 | 0 |
| tensor-parallel size | 16 | 0 | 0 |
| micro-batches (forward passes for FSDP) | 16 | 0 | 0 |
| hidden size | 10 | 1 | 5 (all five FSDP cases: an FSDP trace does not carry it) |

True model inside the consistent-candidate set: 14 of 16. Mean set size 3.1 of 63 catalog entries.

## The misses, in full

- **ho_04, hidden size wrong.** The run used fp32 activations. The trace fixes hidden x bytes-per-element exactly (the solver reported that product correctly) but the solver assigned 2 bytes and so said 8192 instead of 4096. Its evidence line did name the 4-byte alternative, and the candidate set still contained the true model, but the headline value was wrong. The field should have been reported as ambiguous between the two.
- **ho_01, true model not in the set.** A custom model that is not public. Layers and hidden size were recovered correctly. The catalog's only consistent entry (qwen25-14B) differs from the truth in its FFN width, which the collectives do not carry. "Consistent with every recovered field" is true and still misleading: a reader could take that single name for the answer.
- **ho_13, set empty.** Yi-34B is not in the catalog. Layers, hidden size and tensor-parallel size were right, and the empty set is the correct report.

## Known limits (not fixed)

- Hidden size from FSDP traces: not recoverable from collectives alone; the per-layer parameter count is exact but several layer shapes give it.
- Grouped FSDP units (several layers per unit) cannot be told from layers: the solver reports the unit count under a stated assumption and reports "ambiguous" when fewer than three equal units appear. On the local FSDP toy set, one grouped case still reads 3 layers for 6 (the stated assumption fails).
- Vocab size is recovered only when the file carries the embedding shape or a gradient buffer. Neither is in these dry-run traces.
- Not tested: a real `.et` file, pipeline-parallel traces, context/expert parallelism beyond the Mixtral reconstruction, other frameworks (DeepSpeed, NeMo), traces from real hardware.

## Hidden size: the fp32 miss, fixed and re-tested on a second set (2026-12-11)

**Change.** The trace fixes hidden size x bytes per element, not hidden size. The solver no longer assumes 2 bytes. It now (1) reads the hidden size from the embedding weight's shape when the file carries one (exact, and it fixes the element size), else (2) keeps the reading that matches a catalog model with the recovered layer count, else (3) reports hidden size as ambiguous and lists both readings. bf16 is the likelier reading, and the report says so, but it is not read from the file.

**Test.** `blind-test/heldout2/`: 7 new Megatron dry-run cases (4 fp32, 3 bf16; two use a custom shape that is not in the catalog, one is Yi-34B, also not in the catalog), generated and committed with the baseline score before the change was written (commit order is the record). The author of the change chose the cases, so this tests the fix on fresh traces but is not a blind set.

| Hidden size | Before the change | After |
|---|---|---|
| right | 3 | 4 |
| wrong | 4 (all four fp32) | 0 |
| not answered (ambiguous) | 0 | 3 (the three models absent from the catalog) |

**The price.** Cases the old rule got right by luck on a model that is not in the catalog now come back ambiguous. On the first held-out set hidden size goes from 10 right / 1 wrong / 5 not answered to 9 / 0 / 7; on the dev set from 8 right to 7. Layers, tensor-parallel size and micro-batches are unchanged everywhere. The dry-run files carry no embedding shape, so only the real traces get the exact reading (all three real sets now read hidden size exactly).

**This set is spent for tuning, and the first held-out set's truth is published.** `heldout/truth.sealed.json` and `heldout2/truth.sealed.json` are in the repository so the scores can be checked. Anyone who wants a blind test of a later solver needs fresh cases: `blind-test/generate/make_megatron.py` makes them.

## Pipeline-parallel traces (2026-12-11)

**What the solver reads from one rank of one stage.** The stage's role (first, middle or last), its number of layers, its micro-batch count and its recomputed layers, from the stage's own collectives plus its send/receive events. Per micro-batch a stage of n layers issues 6n all-gathers (+1 on the first stage, +2 on the last) and 4n reduce-scatters (+1 on the first, +1 on the last); recomputing r layers adds 2r of each. So (all-gathers - reduce-scatters) = 2n (+1 on the last stage), which gives n whatever r is. The micro-batch count is the send/receive count divided by 2 (first or last stage) or 4 (middle). The total layer count is n x the pipeline size, and one rank's collectives do not carry the pipeline size: it must be supplied (`assumed_pp` in the JSON, or the process-group table of a real file once someone reads it from there). Without it the total is reported as ambiguous.

**What the test is.** `blind-test/dev` (5 cases) and `blind-test/heldout3` (8 cases, sealed truth, opaque ids), written and committed before the solver handled pipelines. Each case is one rank of one stage. The tensor/sequence-parallel collectives are issued by real megatron-core 0.20.0 code (a one-stage dry run); **the send/receive events are composed by the generator** in Megatron's non-interleaved 1F1B order, one activation-sized message per forward and per backward. **No real pipeline trace exists in what we hold, so the send/receive format of a real Chakra file is an assumption, and the test shares the author's reading of it.** The solver was frozen at `ad76ef3` and the held-out set scored once.

| Held-out (8 cases) | Right | Wrong | Not answered |
|---|---|---|---|
| layers per stage | 8 | 0 | 0 |
| stage role | 8 | 0 | 0 |
| tensor-parallel size | 8 | 0 | 0 |
| micro-batches | 8 | 0 | 0 |
| total layers (pipeline size supplied) | 8 | 0 | 0 |
| hidden size | 5 | 0 | 3 |

True model inside the candidate set in 6 of 8 (mean set size 3.4 of 63). The two misses are models that are not in the catalog (Yi-34B, and a custom shape). Hidden size is not answered where the stage has neither the loss all-reduces (only the last stage issues them) nor an embedding shape: the activation buffer is tokens x hidden x bytes, one equation in three unknowns, and the report lists the hidden sizes of catalog models that fit.

**Limits.** Tested on the non-interleaved 1F1B schedule with one micro-batch size, no virtual stages, no pipeline combined with experts or data-parallel gradient traffic, and the composed send/receive format. Interleaved schedules would change the per-micro-batch counts and are not read. A real stage's file may carry its sends and receives differently (batched, with peers, with sizes that include a header).
