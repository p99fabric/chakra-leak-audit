"""Import Megatron on a machine with no GPU packages: the Megatron modules whose import needs a GPU-only package (triton, apex, ...) are replaced, one by one, by
placeholder modules. Only imports are faked; anything that would run such a kernel fails loudly when it is called."""
import importlib, sys, traceback, types

class Dummy:
    def __init__(self, name="dummy"): self.__name__ = name
    def __call__(self, *a, **k):
        if len(a) == 1 and callable(a[0]) and not k: return a[0]
        return Dummy(self.__name__)
    def __getitem__(self, i): return Dummy(self.__name__)
    def __getattr__(self, n):
        if n.startswith("__"): raise AttributeError(n)
        return Dummy(n)
    def __iter__(self): return iter(())

class Placeholder(types.ModuleType):
    def __getattr__(self, n):
        if n.startswith("__"): raise AttributeError(n)
        return Dummy(n)

GPU_ONLY = ("triton", "apex", "flash_attn", "transformer_engine", "amp_C", "fused_layer_norm_cuda", "deep_ep", "nvidia_resiliency_ext", "modelopt", "cuda")
stubbed = []

def seed(modname):
    m = Placeholder(modname); m.__path__ = []; sys.modules[modname] = m
    parent, _, child = modname.rpartition(".")
    if parent in sys.modules: setattr(sys.modules[parent], child, m)
    stubbed.append(modname)

def import_with_stubs(target, limit=60, frame_roots=("/megatron/",)):
    for _ in range(limit):
        try:
            return importlib.import_module(target)
        except ModuleNotFoundError as e:
            tb = traceback.extract_tb(e.__traceback__)
            missing = (e.name or "").split(".")[0]
            if missing not in GPU_ONLY: raise
            # the innermost Megatron frame is the module that wanted the GPU package: replace that module
            frames = [f for f in tb if any(r in f.filename for r in frame_roots)]
            if not frames: raise
            fn = frames[-1].filename
            rel = fn.split("/site-packages/")[-1][:-3].replace("/", ".")
            if rel.endswith(".__init__"): rel = rel[:-9]
            if rel in stubbed or rel == target: raise
            for k in [k for k in sys.modules if k == rel or k.startswith(rel + ".")]: del sys.modules[k]
            seed(rel)
    raise RuntimeError("too many stubs")
