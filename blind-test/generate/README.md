# Generating the framework cases

Every event stream here comes from a real framework, not from a hand-written model of it: Megatron-core's own tensor-parallel layers
(forward, loss, backward) and torchtitan's own FSDP2, both run on a CPU under PyTorch's fake process group, with the `torch.distributed`
call sites recorded as `(kind, per-rank input bytes, group size)` in program order. Ground truth is what the framework was given.
`scripts/workload_gen.py` of a separate repository was NOT used for any case.

## Environment

    PYTHON=<a python with the packages below>        # default: the interpreter running the script
    python 3.12.8, torch 2.15.0, megatron-core 0.20.0 (installed --no-deps), numpy 2.5.5
    torchtitan checkout (TORCHTITAN=<path>) @ 7840219526de9ad2e6697c6520d40172e82f13ad (Wed Nov 18 2026), used via PYTHONPATH (not pip-installed);
    its requirements were pip-installed into the venv above (grain 0.2.18, datasets 5.2.0, pyarrow 25, tensorboard, wandb, tokenizers, renderers 0.1.12, safetensors, einops,
    pillow, spmd_types 0.3.1, torch_checkpointing 0.1.1, torch_remat 0.2.0 from github.com/meta-pytorch/remat@6c05e8d, attn-gym 0.0.20 --no-deps). Installing them left torch and numpy unchanged.
    Hardware: Apple-silicon laptop, 32 GiB, CPU only; no GPU, no network traffic.

The launchers are vendored, unmodified, in `vendor/` (see `vendor/NOTICE.txt`). Scratch outputs go to `$SCRATCH` (default `<tmp>/blind_test_scratch`), outside the repo, because the raw files carry the held-out configuration.

## Commands

    cd blind-test/generate
    python3 make_megatron.py dev          # 8 cases
    python3 make_megatron.py heldout      # 11 cases, ids ho_NN, truth into ../heldout/truth.sealed.json
    python3 make_titan.py dev             # 3 cases converted from existing recordings; add --verify to re-run one and compare
    python3 make_titan.py heldout         # 5 cases
    python3 ../validate_cases.py

`run_log.json` holds seconds and event counts per case (written by the scripts). `--only <id> ...` regenerates single cases. Held-out ids are opaque and shuffled with a fixed seed (`_common.opaque_ids`);
the sealed truth maps them (it also carries the human name as `requested_id`, which the solver must never see).

## What one Megatron run is

`vendor/megatron/dry_run.py` builds `GPTModel` (megatron-core 0.20.0, local spec) with `TransformerConfig(sequence_parallel=True, normalization="RMSNorm", gated_linear_unit=True, add_bias_linear=False,
cross_entropy_loss_fusion=True)` and `position_embedding_type="rope"`, under `FakeTensorMode` (real dimensions, no memory), at rank 3 of `WORLD`, and runs ONE micro-batch of one sequence: forward, loss, backward.
That gives, for L layers: forward = reduce-scatter (embedding), L x [all-gather, reduce-scatter] x 2, all-gather (before the head), then the two loss all-reduces (tokens x 4 B and tokens x 8 B);
backward = (2L+1) x [all-gather, reduce-scatter, all-gather]. That is 10L+7 events per micro-batch, all in the tensor-parallel group. A case file is that list repeated M times (M is in the truth).

Sizes: all-gather input = seq x micro_batch x hidden x dtype / tp, reduce-scatter input = seq x micro_batch x hidden x dtype, loss all-reduces = tokens x 4 and x 8 bytes (dtype-independent).

### What the Megatron dry run does NOT issue (so the cases do not contain it)
- no data-parallel gradient traffic (reduce-scatter / all-reduce of the gradient buffer, parameter all-gather of a distributed optimizer): `dp` > 1 in a truth file is the layout, not something the events show;
- no pipeline send/recv (pp = 1 everywhere), no end-of-step tail (gradient finalization, clipping, the all-reduce of replicated norm gradients), no optimizer collectives;
- no expert-parallel all-to-all (dense models only); no context parallel;
- the world size only sets the tensor-parallel group (`group_size` = tp); `world` = tp x dp in the case file.
Several things were adjusted to make the framework accept the dimensions and are in each truth's `run_notes`: query groups raised to tp when the public kv-head count is below tp (Megatron requires divisibility),
vocabulary padded to a multiple of 128 x tp when needed (neither enters any collective), and a micro-batch of b run as one sequence of seq x b (the dry run has no micro-batch knob; the bytes in every collective are the same).
Known limitation: the dry run is hard-wired to a Llama-style block (RMSNorm, gated MLP, rope, fused cross entropy). The one non-Llama model in the held-out set has a non-gated MLP, LayerNorm and learned positions in
real life; its collectives here follow the Llama-style pattern, and a real Megatron run of such a model with default options can differ at the embedding/loss (the README of `scripts/megatron_mock` in a separate repository records that the default config
issues an all-reduce for the embedding and three loss all-reduces).

## What the torchtitan runs are

`vendor/titan/titan_run.py` runs an unmodified torchtitan (`--comm-backend fake`, `NGPU=<world>`, `LOCAL_RANK=0`, `FAKE_TENSORS=1`) with a recipe from `titan_recipes.py` (torchtitan's own flavor with a 64-token sequence and
the attention backend swapped for a CPU one); the run ends after forward/backward with an expected fake-tensor error in the optimizer step, and the events recorded up to then are written. FSDP2 over all ranks, tp = pp = 1.
Issued: one 8-byte broadcast and a small initial all-gather, per-layer all-gathers (bf16 shard) in forward and backward with prefetch, per-layer reduce-scatters (fp32), embedding and `[norm, lm_head]` groups sharded separately,
and a final 4-byte all-reduce (metrics). Not issued: no tensor/pipeline/context parallel traffic, no activation traffic, one step = one micro-batch, no durations. Model dimensions in the truth are read from torchtitan's
config objects by `titan_dims.py`.
The three dev cases are converted from recordings made earlier with the same launcher and recipe (a separate repository `scripts/fsdp_mock/data/titan_*.json`, torch 2.15.0); `python3 make_titan.py dev --verify` re-runs them and checks equality
(the debug model was re-run during this work and was identical, 26 events).

## Runtimes (this machine; first run, one process per case)

| case | framework | seconds | events |
|---|---|---|---|
| ho_01 | megatron | 5.3 | 3896 |
| ho_02 | megatron | 7.1 | 3868 |
| ho_03 | megatron | 4.3 | 1308 |
| ho_04 | megatron | 4.2 | 1308 |
| ho_05 | torchtitan | 57.2 | 200 |
| ho_06 | torchtitan | 147.9 | 248 |
| ho_07 | megatron | 9.1 | 5068 |
| ho_08 | megatron | 6.6 | 3228 |
| ho_09 | torchtitan | 29.9 | 104 |
| ho_10 | megatron | 4.3 | 2616 |
| ho_11 | megatron | 7.4 | 7736 |
| ho_12 | torchtitan | 119.1 | 248 |
| ho_13 | megatron | 5.7 | 4856 |
| ho_14 | megatron | 4.3 | 2616 |
| ho_15 | megatron | 4.1 | 2296 |
| ho_16 | torchtitan | 18.1 | 104 |
| llama2_13b_tp4 | megatron | 4.7 | 1628 |
| llama2_13b_tp8 | megatron | 4.6 | 1628 |
| llama2_70b_tp8 | megatron | 6.7 | 3228 |
| llama2_7b_tp2 | megatron | 4.6 | 1308 |
| llama2_7b_tp4 | megatron | 4.2 | 1308 |
| llama2_7b_tp4_mbs2 | megatron | 4.2 | 654 |
| llama2_7b_tp8 | megatron | 4.2 | 1308 |
| llama3_8b_tp4 | megatron | 4.3 | 1308 |
| titan_llama3_8b_w16 | torchtitan | converted (re-run: 21-22 s) | 104 |
| titan_llama3_debug_w8 | torchtitan | converted (re-run: 21-22 s) | 26 |
| titan_qwen3_8b_w16 | torchtitan | converted (re-run: 21-22 s) | 116 |

Megatron cases total 100 s (4-9 s each); torchtitan held-out cases total 372 s (the two 70B runs dominate; peak RSS about 10 GB at 70B world 32, which uses a real shard of the model; the 70B world 16 run was the heaviest and finished without swapping trouble).
The torchtitan end-of-run error (a fake-tensor data-dependent op in the optimizer step) is expected: the events up to it are the step's collectives. Re-running `make_titan.py dev --verify` reproduced two recordings exactly.

## Surprises and checks
- Megatron: every case is exactly 10L+7 events per micro-batch (L = layers); no extra collectives beyond the README pattern (2 loss all-reduces at the end of forward, none for the embedding). Group size is tp in every event.
- Streams are independent of heads, kv heads, ffn and vocabulary by construction (as the checks above say); several held-out cases therefore share a one-micro-batch unit with a dev case on purpose (3 of 12 held-out streams), and any two models with the same layers, hidden and token count are indistinguishable from the events alone.
- torchtitan: events carry the leading 8-byte broadcast, a tiny reduce-scatter and the trailing 4-byte all-reduce besides the 3 x layers + a few per-layer collectives; no tensor/pipeline traffic. Embedding and the final [norm, lm_head] group are separate FSDP units (distinct sizes).
- `validate_cases.py` (stdlib) checks every case against the format and the truth/sealed-truth coverage; it reads only the KEYS of the sealed file.
