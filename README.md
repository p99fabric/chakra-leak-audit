# What a Chakra trace gives away about your model, and how to share one more safely

> **Can't send your trace to a hosted simulator?** [weft](https://weftinfra.com) runs air-gapped, inside your own network, so your traces, configs and results never leave it, fabric simulation included. From the authors of this repo; the audit and scrubber below are standalone (see section 5).

A Chakra execution trace records one training run: what each GPU computed, which collectives it joined, how large the messages were, and in what order. Teams share these traces so that network and system simulators (ASTRA-sim and similar) can study their jobs. This repo shows that **a trace is not anonymous**: from one rank's file you can read back the model's depth, width, parallel layout and often much more, with no weights, data or source code. It also gives you a **scrubber** that removes most of that while leaving the trace usable by a simulator.

## Who this is for

| If you are... | Use this for |
|---|---|
| **Sharing a trace** (with a vendor, a cloud, a research group, a public dataset) | Run the audit on your own file to see what it reveals, then the scrub profile to remove most of it. Section "A scrub profile" |
| **Receiving or collecting traces** (a benchmark, a working group, a customer) | Know what the files you hold disclose, and what a contributor would want removed before upload |
| **Building or using a simulator** | See which fields a simulator actually needs (the scrub keeps only those) and which it does not |
| **Curious how much a trace says** | Sections 1 to 3: how the model is recovered, with a blind test and real-file checks |

## Quick start

```
git clone https://github.com/p99fabric/chakra-leak-audit && cd chakra-leak-audit

python3 -m archaudit trace.et --exposure          # what this file reveals (architecture, framework, optimizer, GPU class, ...)
python3 -m archaudit.scrubcli trace.et scrubbed.et --markdown report.md   # keep only what a simulator reads, show before/after
python3 experiments/scrub_demo.py                 # a synthetic example, no real trace needed
```

`--tp N` supplies the tensor-parallel size when a file has no process-group table. Add `--json` for machine-readable output. Traces stay on your machine: nothing is uploaded.

## The short answer

- **Exposed by a normal trace:** layer count, hidden size, tensor/pipeline/data/expert parallel layout, tokens per micro-batch, micro-batches per step, and, from operator shapes, attention heads, key/value heads, feed-forward width, activation, vocabulary, parameter count, GPU architecture, framework, optimizer, capture time, and training throughput.
- **Not exposed:** weights, training data, loss-term weights, and the step count (except early in a run with a torch-native optimizer; see the hyperparameter table).
- **After the scrub:** most operator-level items are gone. Layer count, tensor-parallel layout, tokens per micro-batch and micro-batch count remain, because a simulator needs the collectives that carry them. The scrub does not make a model anonymous, and section "What a scrub cannot remove" says why.

Parts are marked `built`, `prototype` or `planned`. Anything marked `planned` does not exist yet. Disclosure: the authors of this repo also develop [weft](https://weftinfra.com) (section 4); nothing in the audit or the scrubber depends on it.

## 1. Why it works

A transformer with hidden size `h`, `L` layers, sequence length `s` and micro-batch `b` moves a predictable number of bytes per layer. Some dimensions never appear in a collective at all (feed-forward width, heads, vocabulary); those come from other fields of the trace, from the data-parallel gradient buffer, or stay ambiguous. The collectives a layer issues, their sizes and their order follow from the model and the parallel layout. So the trace can be solved for the model. No weights, data or source code are needed, and hashing kernel or module names does not help, because sizes and counts remain.

## 2. How to read the architecture out

| Step | What the trace gives | What it tells you |
|---|---|---|
| 1. Layout | Group sizes, and which collective types appear | Tensor, pipeline and data parallel degrees. All-gather plus reduce-scatter in a tensor group means sequence parallelism; all-to-all means expert parallelism; point-to-point means pipeline stages; a reduce-scatter and all-gather pair per layer across the data-parallel group means FSDP |
| 2. Repeating block | The collective sequence is one block repeated | The block is the layer; the repetitions around it are micro-batches. Period detection finds the boundary |
| 3. Layers | Collectives per block and per micro-batch | Layer count. Example: 161 reduce-scatters per micro-batch = 2 x layers + 1 |
| 4. Hidden size and tokens | Message size = tokens x hidden x bytes per element; loss all-reduces carry the token count | Hidden size and sequence length x micro-batch |
| 5. Vocabulary | The shape of the embedding op's input (present in the real files we hold; not in collectives, which never carry the logits), or the data-parallel gradient buffer when there is one | Vocabulary size (shard size x tensor-parallel degree) |
| 6. Parameters | The gradient buffer reduced across the data-parallel group; the all-reduce of replicated norm weights | Total parameter count; (2 x layers x hidden + hidden) x 4 bytes matches the norm all-reduce exactly when the dimensions are right |
| 7. Expert structure | All-to-all sizes = tokens x hidden x top-k / expert-parallel degree | Top-k and expert-parallel degree; the number of experts is only partly constrained |
| 8. Kernel names and durations | Kernel names such as fused attention or GEMM variants; time per kernel | Attention type, precision, and the feed-forward and attention split as constraints |

Worked example, by hand, on a 16-rank trace labelled Llama-3 70B (tensor parallel 16, sequence parallel; see the operator-shapes section for how it differs from the published model): `prototype`

| Recovered | From | Value |
|---|---|---|
| Layers | 161 reduce-scatters per micro-batch | 80 |
| Hidden size | a 128 MiB reduce-scatter = sequence 8,192 x hidden x 2 bytes | 8,192 |
| Vocabulary | embedding op input shape: shard 8,064 x 16 ranks (not from collectives) | 129,024 |
| Micro-batches | repetitions of the block | 32 |
| Norm parameters | closing all-reduce = (2 x 80 x 8,192 + 8,192) x 4 bytes | matches to the byte |

A second public model, Mixtral-8x22B (32 ranks, tensor parallel 4, expert parallel 8), has a 793-collective micro-batch that was decoded the same way: 3,177 of 3,180 collectives match a generator built from the architecture; the three that differ are data-parallel events 0.088% off in size, unexplained. `prototype`

### What stays ambiguous

The tool must say so rather than guess. Examples: how parameters split between attention and the feed-forward layer when grouped-query attention is used (several combinations give the same totals); the number of experts; whether a model has tied embeddings; anything the framework hides behind a fused kernel. Each recovered field is marked **exact** (determined by the numbers), **derived** (determined given a stated assumption) or **ambiguous** (several values fit, listed).

## 3. The tool and how it is checked

`prototype`: `python3 -m archaudit <trace.et | events.json>` reads one rank's Chakra trace (protobuf or a JSON event list) and prints:

1. the layout it found;
2. the architecture fields, each marked exact, derived or ambiguous;
3. the public architectures in the catalog that are consistent with every number seen.

The prior is a catalog of public models (63 distinct architectures in 72 entries, built from public model configs and published hyperparameters; 37 entries carry the config URL and its SHA-256, the other 35 are recorded as published and are not re-verified here; see `catalog/build_catalog.py`). Families handled: tensor parallelism with sequence parallelism (dense, with recomputation, and mixture-of-experts), and FSDP2. A pipeline-parallel rank (one stage) is read for its role, layers per stage, micro-batches and recomputation; the total layer count needs the pipeline size, which the collectives do not carry.

**Blind test.** Traces were generated from public models by Megatron-core 0.20.0 dry runs and torchtitan FSDP2 runs under fake tensors. The solver was frozen at a commit, then scored once on 16 sealed held-out cases. Layers, tensor-parallel size and micro-batch count: 16 of 16. Hidden size: 10 right, 1 wrong (fp32 activations read as bf16), 5 not recoverable (FSDP traces). The wrong one led to a change: the solver no longer assumes bf16, and reports hidden size as ambiguous when the file and the catalog cannot settle the element size. On a second set of fresh cases written before that change (4 fp32 of 7) hidden size went from 3 right / 4 wrong to 4 right / 0 wrong / 3 ambiguous, at the cost of more ambiguous answers elsewhere; see RESULTS.md. The true model was in the candidate set in 14 of 16 (the two misses are a custom model and one not in the catalog), at a mean set size of 3.1 of 63. The pipeline cases (8 held-out, one rank of one stage) read role, layers per stage and micro-batches 8 of 8; their send/receive events are composed by the generator, since no real pipeline trace is available. Full tables, every miss, and what the tests do not cover: [blind-test/RESULTS.md](blind-test/RESULTS.md). The blind test uses dry-run traces of one rank from two frameworks, not traces from real hardware.

**Real traces.** `real-trace/run_real.py` runs the solver on real Chakra files that stay on your machine (read in place, results git-ignored). On the three real sets we hold (Llama3-70B at TP16, GPT-175B at TP32, Mixtral-8x22B at TP4 x EP8) it gets layers, hidden size and tensor-parallel size right on all three, and the micro-batch count right on the two where the run's metadata and the trace agree. The catalog narrows each to one or two models. This is not a blind result: the Llama and Mixtral traces are where the grammar was first read from. Two things real files taught us that the dry runs did not show: some files record collectives only as c10d CPU ops, with no communication nodes and no process-group sizes (the GPT-175B set; the reader rebuilds sizes from tensor shapes and needs the group size as a stated assumption), and some runs all-reduce the embedding instead of reduce-scattering it, which shifts the recomputation count. Details and limits: [real-trace/README.md](real-trace/README.md). The repo does not include real captured traces; their redistribution rights are unknown.

Limits that apply: results depend on the framework and layout that produced the trace (an FSDP trace and a Megatron trace of the same model look different); fused or custom kernels can hide structure; a trace with its collectives stripped of sizes carries much less. The Llama example above is one layout of one framework.

## 4. If you want to simulate the trace you just scrubbed: weft

A scrubbed trace is meant to be fed to a simulator. [weft](https://weftinfra.com) is the tool from the authors of this repo for predicting how a training job will run before you run it: which parallel layout, how much memory, how long a step takes, and how the network behaves under the traffic. Every number it prints carries an evidence tier (read, formula, modeled, fitted, assumed, unvalidated). It has two parts:

- a **prediction model**, a closed-form capacity and layout model that runs on your machine; it reads traces and needs no network connection once installed;
- a **fabric simulator**, a packet-level-validated network simulator for your topology, oversubscription, routing and placement. It was checked against ns-3 packet-level runs up to 512 NICs; larger jobs run but are modeled, not validated.

Per weftinfra.com, the trace reader, the prediction model and model capture are free to use with an account, and the fabric simulator is a paid tier that is turned on per account (the site lists a free allowance of 3 fabric checks a month, up to 512 GPUs).

## 5. Air-gapped fabric simulation

A trace you cannot share is a trace you cannot send to a hosted simulator. The point of an air-gapped setup is to move the tool to the data: everything runs inside your network, so the trace, your config and the results never leave it. That includes the scrub in this repo, which already runs locally.

weftinfra.com states that weft can run air-gapped, with the trace reader and prediction model working with no network connection, and that network (fabric) simulation can also run inside your site so nothing goes to their servers. It does not publish the install steps or price for the air-gapped option; ask them at [weftinfra.com](https://weftinfra.com) (the "air-gapped" section) for current availability and terms. This repo contains none of weft's code.

Air-gapped means the vendor never sees your data. It does not hide anything from your own staff, and you still have to trust or verify the binary.

If your goal is only to share a trace safely, you do not need weft: the scrub in this repo is standalone.


## What else a trace gives away (`--exposure`)

`python -m archaudit trace.et --exposure` (and `real-trace/run_real.py --exposure`) prints a ledger beyond the architecture fields, each row tiered *read* / *derived* / *inferred* / *not exposed*, with how it was obtained:

- from the collectives: family, layers, hidden size, tensor-parallel degree, tokens per micro-batch, micro-batches per step, recomputation, data-parallel degree, gradient-buffer size (a parameter count when present), a parameter-count range from hidden size and layers, the matching public architecture;
- from the file's own records: capture time, training framework, optimizer, attention kernel and position-embedding names (operator and kernel names), GPU compute time and collective time;
- inferred from durations: the achieved TFLOP/s per GPU (a hint at the GPU generation, weak) and the achieved collective bandwidth between tensor-parallel ranks (NVLink class vs. a couple of NICs).

Rows that stay *not exposed* are listed on purpose: number of steps and retraining cadence (one trace has no step count), weights, data, loss, learning-rate schedule, feed-forward width and head counts unless a public model matches. Run on the three real sets, the ledger reads framework, optimizer and capture date as plainly as it reads the layer count; those results are not committed. The GPU-generation row uses an assumed 10-16 x hidden^2 parameters per layer and a datasheet peak, so treat it as a hint; it is skipped for mixture-of-experts files and for files without durations.


### The operator shapes are the larger leak

The collectives fix a model's hidden size, layer count and parallel layout. The file also records the **input shape of every operator**, and those fix everything else. `archaudit/shapes.py` reads them (`--exposure` on a `.et` file) and, on the three real rank files we hold, returns without any catalog:

| | Llama3-70B-named set | GPT-175B set | Mixtral-8x22B set |
|---|---|---|---|
| attention heads / key-value heads / head size | 64 / **64** / 128 | 96 / 96 / 128 | 48 / 8 / 128 |
| feed-forward width, activation, norm | 28,672, SwiGLU, RMSNorm | 49,152, GELU, LayerNorm with biases | 16,384, SwiGLU, RMSNorm |
| positions | rotary | learned table of 2,048 | rotary |
| experts / per token | - | - | 8 / 2 |
| sequence length x micro-batch | 8,192 x 1 | 2,048 x 1 | 4,096 x 1 |
| padded vocabulary (tokenizer hint) | 129,024 (Llama 3) | 53,248 (GPT-2 BPE family) | 32,256 (SentencePiece 32k) |
| parameters from the shapes | 78.9-80.0 B | 174.6-175.3 B | 140.4-140.6 B (38.8 B active) |
| GPU architecture (kernel names) | Hopper | not recorded | Hopper |
| compute rate from exact FLOPs / GPU busy time | 573-609 TFLOP/s (58-62% of H100 peak) | no durations | 559-579 TFLOP/s (57-59%) |

Checks: the Mixtral parameter count lands on the published 141 B total and 39 B active, and its non-expert parameters computed from the shapes (5.332 B) match the size of the file's own gradient buffer (5.343 B) to 0.2%; the GPT-175B and Mixtral rows agree with the catalog models the collectives matched. **The set labelled Llama3-70B differs from the published Llama 3 70B in its attention layout**: its fused QKV weight has (64 + 2 x 64) x 128 rows, so it is multi-head attention with 64 key/value heads (about 80 B parameters), where the published model has 8. We do not know how that run was configured; it may be a variant or a loosely named run, and we make no claim about the label. The point is the method: a name match from collectives alone would call it Llama 3 70B, and the shapes show otherwise. The tokenizer family is a hint (padding to a multiple of 128 x tp is a Megatron convention, other tokenizers share vocabulary sizes). Learned from this: stripping or rounding message sizes does nothing against the shapes, which are in separate fields.


### Topology, time and the buffer check (same ledger)

- **Process-group table.** The file lists the member ranks of every group this rank belongs to: on the Mixtral set world size 32, a tensor group of ranks 0-3 and an expert/data group at stride 4 (3, 7, ..., 31), plus CPU (Gloo) groups. That fixes the launcher's rank order and which GPUs share a node (given the GPUs per node).
- **Kernel time by kind.** Durations are recorded for every kernel, start times are not (in these files): communication is 87-90% of the summed kernel time on the Llama and Mixtral ranks, but those kernels include waiting for other ranks, and overlap between compute and communication cannot be read (stated in the ledger as not exposed).
- **Buffer check.** The job zeroes one flat buffer per step, whose size is a second, independent count of parameters. Mixtral: the expert buffer is exactly layers x 3 x hidden x ffn / tp = 4,227,858,432 elements, confirming experts, width and layers; the non-expert buffer matches the shape-derived count to 0.2%. **Llama and GPT: the file's buffer is 8% and 12% above the shape-derived count** (86.5 B vs 80.0 B; 196 B vs 175 B). We do not know whether that is padding or parameters the shapes do not show, so the parameter count for those two is stated as good to about 10%, not 1%.


### Training efficiency and cost (same ledger)

With the shapes, the world size and the capture window the ledger also prices the run: global batch per optimizer step, wall-clock of the traced step, tokens per second per GPU, GPU-hours per trillion tokens, utilisation including waiting, and whether the tensor-parallel group crosses the network (fastest collective bandwidth: NVLink-class vs a couple of NICs). On the three sets: Llama-named 262,144 tokens/step, 84 tokens/s/GPU, 3.3 M GPU-hours per trillion tokens, 4.3-4.6% of an H100's peak (tensor group over the network at 23 GB/s); Mixtral 131,072 tokens/step, 210 tokens/s/GPU, 1.3 M GPU-hours per trillion, 5.1-5.3% (tensor group on NVLink); GPT 65,536 tokens/step, 15 tokens/s/GPU. Assumptions, stated in the ledger: the capture window is read as milliseconds (the file does not say; it is consistent with the kernel time where durations exist), tracing slows a step so time is an upper bound and utilisation a lower bound, and a single traced step may not represent the steady state. These are the figures a competitor would want, which is why they are in the ledger.


### Training procedure, from operator names (same ledger)

Operator and kernel names carry software and procedure facts the collectives cannot: the loss family (next-token cross-entropy, vocabulary-parallel; plus a mixture-of-experts auxiliary load-balancing loss on the Mixtral set), the optimizer class (Megatron distributed fused Adam keeping bf16 parameters with fp32 remainder bits instead of fp32 master weights; fused Adam on the Mixtral set), gradient-norm clipping (one clamp of the clip coefficient per step, on the Llama and GPT sets, not seen on Mixtral), dropout with probability above zero (GPT only), activation checkpointing through torch checkpoint, sequence parallelism, the all-to-all token dispatcher, the PyTorch multi-process DataLoader (one fetch per micro-batch), and the profiler step. The GPT set's 320 checkpoint calls over 32 micro-batches is 10 checkpointed layers per micro-batch: the same 10 the collectives gave independently. Loss-term weights, the learning-rate schedule, the data and the step count remain absent. Earlier text said the "loss design" was not exposed; the loss family is, the weights of its terms are not.


### Step count, cadence, schedule, loss weights, data, weights: what is and is not exposed

Tested, not argued. Scalar arguments of every operator are recorded in the file (`archaudit/hyperparams.py`; the toy PyTorch run is `experiments/torch_hparams_probe.py`):

| item | verdict | evidence |
|---|---|---|
| learning rate and its schedule | **exposed when the optimizer is torch-native**, not in our three real files | `aten::_fused_adamw_` records lr, betas and weight decay per call, so a trace of several steps reads the warmup/decay curve (toy run: 7.5e-5, 1.5e-4, 2.25e-4). Megatron/Apex fused Adam runs inside an extension and records nothing: the three real traces show no optimizer scalars. |
| step count | **exposed early in training, with a foreach optimizer** | the Adam bias-correction scalar sqrt(1 - beta2^t) gives t (toy run recovers 1, 2, 3); with beta2 = 0.95 it saturates after a few hundred steps, with 0.999 after a few thousand, so it cannot date a run in steady state. A fused kernel receives the step as a tensor: not recorded. Real files: not exposed. |
| cadence (how often it retrains) | not from one file; **inferable from several** | capture time (`meta.time`, to the second) of traces of the same job, divided by the step time, bounds the steps between captures. Not testable on our files (three different jobs). `ProfilerStep#0` says each trace is the first profiled step, not a numbered one. |
| loss-term weights | partly | label smoothing is an argument of the loss (toy run 0.1; Mixtral reads 0.0); the loss family is in the names. The MoE auxiliary-loss coefficient and the gradient-clip threshold are not recorded (clip threshold tested: the clamp's max is always 1.0, max_norm appears nowhere). |
| other recorded hyperparameters | exposed | dropout probability (GPT 0.1; Llama and Mixtral 0.0), attention dropout 0.0, attention softmax scale 0.088388 = 1/sqrt(128), causal mask, norm epsilon 1e-5. Floats keep six decimals (an epsilon of 1e-8 is lost). |
| the data | not exposed | tensor contents are never recorded; only shapes. Token ids, documents, mixture and packing do not appear. |
| the weights | not exposed | shapes only. Initialisation ops do not run inside a training step. |

## A scrub profile: keep what a simulator reads, drop the rest (`built`)

Most of what this repository reads out of a trace is not needed to simulate it. `archaudit/scrub.py` rewrites a `.et` file keeping only the fields a network or system simulator reads, and `archaudit.scrubcli` shows what the audit finds in the original and in the scrubbed copy.

```
python3 -m archaudit.scrubcli in.et out.et [--tp N] [--markdown report.md]
python3 experiments/scrub_demo.py          # the synthetic example below, written to experiments/scrub_demo.md
```

**Kept** (the simulator view): node ids, types, control and data dependencies, durations, the communication attributes (collective type, size, process group, source, destination, tag, priority, involved dimensions), `is_cpu_op` and `stream`, and the process-group table reduced to group name, member ranks and size.

**Removed**: operator and kernel names (each node is renamed to its type), the `inputs` and `outputs` of every operator (shapes, dtypes and scalar arguments), start timestamps, every attribute not listed above (`rf_id`, `fw_parent`, `scope`, `tid`, `op_schema` and the like), capture metadata (process id, wall-clock time, capture window), and the process-group descriptions and backend settings.

**Check that it is the same trace to a simulator.** `sim_fingerprint` hashes what a simulator reads; the original and the scrubbed file give the same value, and a test asserts it. Durations are kept, so a simulator's compute and communication times are unchanged.

### What it removes, on a synthetic example

A made-up 8-layer grouped-query model at tensor-parallel 4 (`experiments/make_toy_trace.py`; no real trace is in this repository). The file shrinks to 35% of its size. Of the 50 items the audit finds in the original, **35 are removed**, 2 are less exact and **13 remain**:

- Removed: attention heads, key/value heads, head size, feed-forward width, activation function, norm type, position encoding, sequence length and micro-batch size separately, vocabulary size and tokenizer family, GPU architecture, parameter count and its buffer check, dropout, label smoothing, optimizer, learning rate, betas and weight decay, when it was captured, step wall-clock, throughput, GPU-hours per trillion tokens, utilisation, profiler step.
- Less exact: hidden size (the embedding shape is gone, so two readings remain, `1024` at 2 bytes or `512` at 4 bytes, and a catalog entry settles it only when the model is in it); global batch (the sequence count is lost).
- Still exposed: model family, **layers**, **tensor-parallel layout**, **tokens per micro-batch**, **micro-batches per step**, recomputation, number of GPUs and which ranks share each group, data-parallel degree, GPU compute time and time in collectives, and the interconnect class of the tensor-parallel ranks.

The full table is in `experiments/scrub_demo.md`.

### What a scrub cannot remove

A simulator needs the collectives: their type, size, order and group. Those alone give the layer count, the layout, the tokens per micro-batch and the number of micro-batches, and the hidden size up to the element-size ambiguity. The durations it needs give the interconnect class and the time split. So a scrubbed trace still tells a reader the depth and width of the model, how it was parallelised, and how fast the cluster ran it. It no longer tells them heads, feed-forward width, vocabulary, framework, optimizer, hyperparameters, the GPU generation or when it ran.

### Lossy options, and why they do not help much

`--size-bits N` rounds collective sizes to N significant bits; `--durations round` keeps two significant digits of each duration. Both change what a simulator computes, so they are off by default. Rounding sizes protects little: a message is tokens x hidden x bytes, which is a power of two or a small multiple of one for most models. Of the 63 models in `catalog/`, the exact size of one activation message (at sequence 8192) needs one significant bit for 33, two for 12 and three for 11; only 7 need more. Rounding to three bits therefore leaves 56 of 63 exact, and to two bits leaves 45 exact; going below that would change simulated volumes by tens of percent. The test `test_size_rounding_is_lossy_and_power_of_two_sizes_are_unchanged` pins the arithmetic.

### What this does and does not show

- It shows that the fields listed as removed carry the information the audit uses for those items, and that removing them leaves what a simulator reads unchanged. It does not show that a simulator needs nothing else: ASTRA-sim and similar tools may read fields this profile drops; check the one you use.
- The toy trace is made up to contain the fields real PyTorch-derived traces carry. The scrub was also run on one real rank file held locally (next bullet).
- On that real rank file (615 MB, 1.17 million nodes, one rank of a 16-GPU tensor-parallel set; the file is not in this repository and is not named): the scrubbed copy is 11% of the size, what a simulator reads is identical, and of the 59 items the audit found in the original **44 are removed, 3 are less exact and 12 remain**, the same ones as in the toy example. The GPU architecture, framework, optimizer, vocabulary, heads, feed-forward width, parameter count (to about 10%), compute rate, utilisation and step wall-clock are gone; layers, hidden size (two readings), tensor-parallel degree, tokens and micro-batches per step, and the interconnect class remain. The list of published architectures it could match grew from 2 to 5 candidates, because the catalog match now has fewer fields to rule entries out.
- Nothing here hides the model from someone who also knows the cluster and the job's batch size and layout, or who can compare against a public model's collective sizes: the remaining items identify the model's depth and width closely enough to match a published architecture.


## License

Source-available, not open source: see [LICENSE](LICENSE). In short, you may use, copy and modify the software for your own internal purposes, commercial ones included, and what you produce with it (reports, scrubbed traces) is yours to share. You may not redistribute the software, and you may not use it as part of, or inside, a cloud, hosted or software-as-a-service offering for others. For anything else, ask for a separate license.
