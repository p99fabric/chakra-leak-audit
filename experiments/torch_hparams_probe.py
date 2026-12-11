"""Which hyperparameters does a stock PyTorch execution trace record? A 3-step toy run with a warmup+cosine schedule, AdamW(betas 0.9/0.95, wd 0.1),
dropout 0.1, label smoothing 0.1 and clip_grad_norm_(0.37). Usage: python torch_hparams_probe.py fused|foreach  (needs torch; writes et_<mode>.json).
Then: python -c "from archaudit import hyperparams as H; print(H.derive(H.collect_from_pytorch_json('et_fused.json')))"
Observed: the fused AdamW call carries lr per step, betas, weight decay; the foreach path carries the bias correction (Adam step index);
dropout and label smoothing are arguments; the clip threshold (0.37) is recorded nowhere."""
import torch, torch.nn as nn, math, json, sys
from torch.profiler import ExecutionTraceObserver
fused = sys.argv[1] == "fused"
torch.manual_seed(0)
m = nn.Sequential(nn.Embedding(100, 32), nn.Dropout(0.1), nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 100))
opt = torch.optim.AdamW(m.parameters(), lr=3e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1, foreach=not fused, fused=fused if fused else None)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 4) * (0.5 * (1 + math.cos(math.pi * s / 1000))))
lossf = nn.CrossEntropyLoss(label_smoothing=0.1)
et = ExecutionTraceObserver(); et.register_callback(f"et_{sys.argv[1]}.json"); et.start()
for step in range(3):
    x = torch.randint(0, 100, (4, 8))
    y = torch.randint(0, 100, (4, 8))
    loss = lossf(m(x).view(-1, 100), y.view(-1)) / 2
    loss.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(), 0.37)
    opt.step(); sched.step(); opt.zero_grad()
et.stop(); et.unregister_callback()
