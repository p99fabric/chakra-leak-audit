"""Spike A: run a real Megatron-core GPT step on a CPU machine under PyTorch's fake process group, and record every collective it issues."""
import sys, os, warnings, importlib, contextlib
warnings.filterwarnings("ignore")
import torch, torch.distributed as dist
from torch.testing._internal.distributed.fake_pg import FakeStore

# 1) record collectives. Installed BEFORE Megatron is imported: it binds dist.all_gather_into_tensor etc. at import time.
LOG = []
FLOP_MARKS = []; BYTE_MARKS = []; OP_MARKS = []          # FLOPs executed since the previous collective, recorded at each collective call
FC = [None]
def _wrap(name, kind, in_arg, in_name):
    real = getattr(dist, name, None)
    if real is None: return
    def f(*a, **k):
        t = a[in_arg] if len(a) > in_arg else k.get(in_name)
        g = k.get("group")
        if g is None and len(a) > in_arg + 1 and not isinstance(a[in_arg + 1], (int, str)) and name != "all_reduce": g = a[in_arg + 1]
        try: gs = dist.get_world_size(g) if g is not None else dist.get_world_size()
        except Exception: gs = -1
        LOG.append((kind, t.numel() * t.element_size(), gs))
        FLOP_MARKS.append(FC[0].get_total_flops() if FC[0] is not None else 0)
        BYTE_MARKS.append(BM[0].nongemm_bytes if BM[0] is not None else 0); OP_MARKS.append(BM[0].nongemm_ops if BM[0] is not None else 0)
        return real(*a, **k)
    setattr(dist, name, f)
for args in (("all_gather_into_tensor", "ALLGATHER", 1, "input_tensor"), ("_all_gather_base", "ALLGATHER", 1, "input_tensor"),
             ("reduce_scatter_tensor", "REDUCESCATTER", 1, "input"), ("_reduce_scatter_base", "REDUCESCATTER", 1, "input"),
             ("all_reduce", "ALLREDUCE", 0, "tensor"), ("broadcast", "BROADCAST", 0, "tensor")):
    _wrap(*args)


from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten
VIEWS = {"view", "_unsafe_view", "expand", "permute", "transpose", "t", "slice", "select", "unsqueeze", "squeeze", "alias", "detach", "as_strided", "split",
         "split_with_sizes", "unbind", "chunk", "narrow", "view_as", "reshape", "contiguous", "lift_fresh", "_to_copy_noop", "ones", "zeros", "empty", "empty_like", "arange",
         "empty_strided", "new_empty", "new_empty_strided", "new_zeros", "new_ones", "full", "scalar_tensor", "zeros_like", "ones_like", "randint", "randn", "rand",
         "clone_noop", "is_same_size", "numel", "size", "stride", "storage_offset", "dim", "sym_size", "sym_stride"}
class ByteMode(TorchDispatchMode):
    """Per call of a non-view op: kernels += 1; bytes += bytes of every tensor read and written. GEMM-type ops are counted separately (their time is FLOP-bound)."""
    def __init__(self):
        super().__init__(); self.nongemm_bytes = 0; self.nongemm_ops = 0; self.gemm_bytes = 0; self.gemm_ops = 0
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        name = func.overloadpacket.__name__
        if name in VIEWS or name.startswith("_c10d") or name.startswith("c10d"): return out
        b = 0; scores = False
        for t in tree_flatten((args, kwargs or {}, out))[0]:
            if isinstance(t, torch.Tensor):
                b += t.numel() * t.element_size()
                if t.dim() >= 3 and t.shape[-1] == SEQ_LEN and t.shape[-2] == SEQ_LEN: scores = True
        if scores: return out        # the local-spec attention materializes S x S scores; the real run used a fused kernel that never writes them, so this traffic is not counted
        if any(x in name for x in ("mm", "bmm", "matmul", "addmm", "baddbmm", "scaled_dot_product", "_flash_attention", "_efficient_attention")):
            self.gemm_bytes += b; self.gemm_ops += 1
        else:
            self.nongemm_bytes += b; self.nongemm_ops += 1
        return out
BM = [None]
SEQ_LEN = int(os.environ.get('SEQ', 64))

# 2) import Megatron with placeholders for the GPU-only modules it would otherwise need
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import megatron_dry as D
D.import_with_stubs("megatron.core.parallel_state")

# 3) the few places that assume a GPU. None of them changes which collectives run.
torch.cuda.current_device = lambda: "cpu"                                         # buffers "on the current device" land on the CPU
_tn = importlib.import_module("megatron.core.transformer.torch_norm")              # the torch norm refuses sequence parallel; TE/Apex norms mark their params instead
def _new(cls, config, hidden_size, eps=1e-5, persist_layer_norm=False, zero_centered_gamma=False, normalization="LayerNorm"):
    inst = (torch.nn.RMSNorm if config.normalization == "RMSNorm" else torch.nn.LayerNorm)(normalized_shape=hidden_size, eps=eps)
    for p in inst.parameters(): setattr(p, "sequence_parallel", config.sequence_parallel)
    inst.returns_residual = False
    return inst
_tn.WrappedTorchNorm.__new__ = _new
_rnd = importlib.import_module("megatron.core.tensor_parallel.random")             # the CUDA RNG tracker only matters for dropout (0 here)
_rnd.CudaRNGStatesTracker.fork = lambda self, *a, **k: contextlib.nullcontext()


_real_new_group = dist.new_group
def _fake_group(*a, **k):
    k["backend"] = "fake"; k.pop("pg_options", None)                              # every group is a fake group, whatever backend Megatron asks for
    return _real_new_group(*a, **k)
dist.new_group = _fake_group

DT = torch.bfloat16 if os.environ.get('DTYPE') == 'bf16' else torch.float32
WORLD, TP, RANK = int(os.environ.get("WORLD", 16)), int(os.environ.get("TP", 16)), int(os.environ.get("RANK", 3))
PP = int(os.environ.get("PP", 1))

# Optional: MEGATRON_ARGS="<a Megatron command line>" runs Megatron's OWN argument parser and validator (megatron.training.arguments) and builds the model config from the result,
# so the dry run executes exactly the configuration those arguments describe. Without it the env-var path below is unchanged.
ARGS = None
if os.environ.get("MEGATRON_ARGS"):
    import shlex
    D.import_with_stubs("megatron.training.arguments")
    import megatron.training.arguments as _A
    _A.get_device_arch_version = lambda: int(os.environ.get("ARCH", 9))             # shim: the validator asks the GPU (9 = Hopper, 10 = Blackwell); the emitter takes it from the target system
    torch.cuda.get_device_capability = lambda *a: (int(os.environ.get("ARCH", 9)), 0)
    sys.argv = ["megatron"] + shlex.split(os.environ["MEGATRON_ARGS"])
    os.environ["WORLD_SIZE"], os.environ["RANK"] = str(WORLD), str(RANK)
    ARGS = _A.validate_args(_A.parse_args())
    TP, PP = ARGS.tensor_model_parallel_size, ARGS.pipeline_model_parallel_size
    DT = torch.bfloat16 if ARGS.bf16 else (torch.float16 if ARGS.fp16 else torch.float32)
dist.init_process_group(backend="fake", store=FakeStore(), rank=RANK, world_size=WORLD)
from megatron.core import parallel_state as ps
ps.initialize_model_parallel(tensor_model_parallel_size=TP, pipeline_model_parallel_size=PP)
STAGE = ps.get_pipeline_model_parallel_rank()
print("model parallel initialized: tp size", ps.get_tensor_model_parallel_world_size())

from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
L, H, S, V = int(os.environ.get("LAYERS", 2)), int(os.environ.get("HIDDEN", 256)), int(os.environ.get("SEQ", 64)), int(os.environ.get("VOCAB", 1024))
HEADS, FFN, GROUPS = int(os.environ.get("HEADS", 16)), int(os.environ.get("FFN", 4 * H)), int(os.environ.get("GROUPS", 0)) or None
cfg = TransformerConfig(num_layers=L, hidden_size=H, num_attention_heads=HEADS, ffn_hidden_size=FFN, num_query_groups=GROUPS, tensor_model_parallel_size=TP, pipeline_model_parallel_size=PP,
                        sequence_parallel=True, use_cpu_initialization=True, hidden_dropout=0.0, attention_dropout=0.0, params_dtype=DT, bf16=(DT == torch.bfloat16),
                        pipeline_dtype=DT, bias_activation_fusion=False, apply_rope_fusion=False, add_bias_linear=False, normalization="RMSNorm",
                        gated_linear_unit=True, activation_func=torch.nn.functional.silu, cross_entropy_loss_fusion=True)
if ARGS is not None:
    from megatron.training.argument_utils import core_transformer_config_from_args
    for _k, _v in dict(use_cpu_initialization=True, hidden_dropout=0.0, attention_dropout=0.0, bias_activation_fusion=False, apply_rope_fusion=False,   # CPU: no fused kernels, no dropout
                       masked_softmax_fusion=False, persist_layer_norm=False, gradient_accumulation_fusion=False, bias_gelu_fusion=False).items():
        if hasattr(ARGS, _k): setattr(ARGS, _k, _v)          # set on the parsed arguments: the config constructor validates them itself
    cfg = core_transformer_config_from_args(ARGS)
    L, H, S, HEADS = ARGS.num_layers, ARGS.hidden_size, ARGS.seq_length, ARGS.num_attention_heads
    SEQ_LEN = S
import contextlib
from torch.utils.flop_counter import FlopCounterMode
from torch._subclasses.fake_tensor import FakeTensorMode
FAKE = os.environ.get("FAKE") == "1"
ctx = FakeTensorMode(allow_non_fake_inputs=True) if FAKE else contextlib.nullcontext()
ctx.__enter__()
model = GPTModel(config=cfg, transformer_layer_spec=get_gpt_layer_local_spec(), vocab_size=V, max_sequence_length=S, pre_process=ps.is_pipeline_first_stage(), post_process=ps.is_pipeline_last_stage(),
                 parallel_output=True, share_embeddings_and_output_weights=False, position_embedding_type="rope")
print("model built:", sum(p.numel() for p in model.parameters()), "params on this rank")
LOG.clear(); FLOP_MARKS.clear(); BYTE_MARKS.clear(); OP_MARKS.clear()
BM[0] = ByteMode(); BM[0].__enter__()
fc = FlopCounterMode(display=False); FC[0] = fc; fc.__enter__()
ids = torch.randint(0, V, (1, S)); pos = torch.arange(S).unsqueeze(0); labels = torch.randint(0, V, (1, S))
mask = torch.ones(1, 1, S, S, dtype=torch.bool).tril().logical_not()
if not ps.is_pipeline_first_stage():
    hid = torch.zeros(S // TP, 1, H, dtype=DT, requires_grad=True); model.set_input_tensor(hid)         # the activation received from the previous stage
    ids = pos = None
loss = model(ids, pos, mask, labels=labels if ps.is_pipeline_last_stage() else None)
nf = len(LOG)
loss.float().mean().backward()
TOTAL = fc.get_total_flops(); fc.__exit__(None, None, None); BM[0].__exit__(None, None, None)
ctx.__exit__(None, None, None)
code = {"ALLGATHER": "A", "REDUCESCATTER": "R", "ALLREDUCE": "r", "BROADCAST": "b"}
seq = "".join(code[k] for k, _, _ in LOG)
print(f"forward collectives: {nf} | {seq[:nf]}")
print(f"backward collectives: {len(LOG) - nf} | {seq[nf:]}")
sizes = sorted({(k, b) for k, b, _ in LOG})
import json
dmarks = lambda m: [m[0]] + [m[i] - m[i - 1] for i in range(1, len(m))]
marks = [FLOP_MARKS[0]] + [FLOP_MARKS[i] - FLOP_MARKS[i - 1] for i in range(1, len(FLOP_MARKS))]
if os.environ.get("OUT"):
    json.dump({"events": [{"kind": k, "bytes": b, "group_size": g, "flops_before": f, "mem_bytes_before": mb, "kernels_before": ko} for (k, b, g), f, mb, ko in zip(LOG, marks, dmarks(BYTE_MARKS), dmarks(OP_MARKS))], "flops_after_last": TOTAL - FLOP_MARKS[-1],
               "flops_total": TOTAL, "forward_events": nf, "config": {"layers": L, "hidden": H, "seq": S, "tp": TP, "pp": PP, "stage": STAGE}}, open(os.environ["OUT"], "w"))
print("total FLOPs on this rank (fwd+bwd, one micro-batch): %.4g" % TOTAL)
print("distinct (kind, bytes):", sizes)
