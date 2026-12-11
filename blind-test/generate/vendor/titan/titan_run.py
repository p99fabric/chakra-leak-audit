#!/usr/bin/env python3
"""Run a real torchtitan training script under its own fake process group (`--comm-backend fake`) with our collective recorder installed first, and write what FSDP2 (and whatever else the recipe
uses) issued: (kind, per-rank input bytes, group size) in program order. torchtitan: https://github.com/pytorch/torchtitan (BSD-3). Usage (cwd = a torchtitan checkout, python with its requirements):
  NGPU=16 LOCAL_RANK=0 OUT=events.json python titan_run.py --module torchtitan_recipes.models.llama3 --config llama3_8b --comm-backend fake [--override ...]"""
import json, os, runpy, sys
import torch, torch.distributed as dist

LOG = []
def _wrap(name, kind, in_arg, in_name):
    real = getattr(dist, name, None)
    if real is None:
        return
    def f(*a, **k):
        t = a[in_arg] if len(a) > in_arg else k.get(in_name)
        g = k.get("group")
        try:
            gs = dist.get_world_size(g) if g is not None else dist.get_world_size()
        except Exception:
            gs = -1
        try:
            LOG.append((kind, int(t.numel() * t.element_size()), gs))
        except Exception:
            pass
        return real(*a, **k)
    setattr(dist, name, f)
for args in (("all_gather_single", "ALLGATHER", 1, "input_tensor"), ("reduce_scatter_single", "REDUCESCATTER", 1, "input"), ("all_gather_into_tensor", "ALLGATHER", 1, "input_tensor"),
             ("reduce_scatter_tensor", "REDUCESCATTER", 1, "input"), ("all_reduce", "ALLREDUCE", 0, "tensor"), ("broadcast", "BROADCAST", 0, "tensor"), ("all_to_all_single", "ALLTOALL", 1, "input")):
    _wrap(*args)

# torchtitan picks the accelerator through torch._utils._get_available_device_type(); on a machine without CUDA force the CPU and give torch.cpu the few device calls it expects.
torch._utils._get_available_device_type = lambda: "cpu"
for _n, _f in (("set_device", lambda d=None: None), ("current_device", lambda: 0), ("memory_allocated", lambda d=None: 0), ("max_memory_allocated", lambda d=None: 0), ("reset_peak_memory_stats", lambda d=None: None),
               ("empty_cache", lambda: None), ("mem_get_info", lambda d=None: (1 << 40, 1 << 40)), ("get_device_properties", lambda d=None: type("P", (), {"name": "cpu", "total_memory": 1 << 40})()),
               ("get_device_name", lambda d=None: "cpu"), ("memory_reserved", lambda d=None: 0), ("max_memory_reserved", lambda d=None: 0), ("memory_stats", lambda d=None: {})):
    if _n == "current_device" or not hasattr(torch.cpu, _n):
        setattr(torch.cpu, _n, _f)

import torch.nn.attention as _A
_orig_sdpa = _A.sdpa_kernel
import contextlib
@contextlib.contextmanager
def _math_sdpa(backends, set_priority=False):      # the recipe asks for cuDNN / flash attention, which do not exist on CPU; attention is not communication
    with _orig_sdpa([_A.SDPBackend.MATH]):
        yield
_A.sdpa_kernel = _math_sdpa
torch.compile = lambda fn=None, **kw: (fn if fn is not None else (lambda f: f))     # no inductor on this CPU dry run: eager is enough to issue the same collectives
_orig_mm = torch.mm
def _mm(a, b, *args, out_dtype=None, **kw):                                  # torchtitan's linear backward asks for mm(..., out_dtype=...), which has no CPU kernel
    return _orig_mm(a, b, *args, **kw) if out_dtype is None else _orig_mm(a.to(out_dtype), b.to(out_dtype), *args, **kw)
torch.mm = _mm
def _wrap_dtype(name, nmat):
    orig = getattr(torch, name)
    def f(*args, out_dtype=None, **kw):
        if out_dtype is None:
            return orig(*args, **kw)
        args = tuple(a.to(out_dtype) if hasattr(a, "to") and i < nmat else a for i, a in enumerate(args))
        return orig(*args, **kw)
    setattr(torch, name, f)
_wrap_dtype("addmm", 3); _wrap_dtype("bmm", 2); _wrap_dtype("baddbmm", 3); _wrap_dtype("matmul", 2)
import torch.nn.attention.flex_attention as _FA
import torch.nn.functional as _F
def _flex_as_sdpa(q, k, v, score_mod=None, block_mask=None, scale=None, enable_gqa=False, return_lse=False, return_aux=None, kernel_options=None, **kw):     # FlexAttention has no CPU backward; attention moves no data between ranks
    out = _F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale, enable_gqa=enable_gqa)
    if return_aux is not None:
        return out, type("Aux", (), {"lse": None, "max_scores": None})()
    return (out, None) if return_lse else out
_FA.flex_attention = _flex_as_sdpa
dist.barrier = lambda *a, **k: None          # the fake backend would route it to the accelerator (mps here); it moves no data

import atexit
def _dump():
    out = os.environ.get("OUT")
    if out:
        json.dump({"events": LOG, "argv": sys.argv[1:], "torch": torch.__version__}, open(out, "w"))
    print("recorded collectives:", len(LOG))
atexit.register(_dump)
sys.argv = ["torchtitan.train"] + sys.argv[1:]
import torchtitan.tools.utils as _TU
_TU.get_local_device = lambda: torch.device("cpu")           # not "cpu:0": fake and real tensors must agree on the device
if os.environ.get("FAKE_TENSORS") == "1":
    # No real math: the model's forward and backward run on FakeTensors (shape and dtype only), as in the Megatron dry run. Only TrainingEngine.forward_backward is wrapped: the mesh construction,
    # model build and FSDP application stay real (they need real rank tensors), and the optimizer step and metrics that follow need real values, so the run ends there (its error is expected).
    from torch._subclasses.fake_tensor import FakeTensorMode
    import torchtitan.training_engine as _TE
    _orig_fb = _TE.TrainingEngine.forward_backward
    def _fake_fb(self, *a, **k):
        with FakeTensorMode(allow_non_fake_inputs=True):
            return _orig_fb(self, *a, **k)
    _TE.TrainingEngine.forward_backward = _fake_fb
runpy.run_module("torchtitan.train", run_name="__main__")
