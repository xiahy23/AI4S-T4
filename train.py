"""
Autoresearch T3 training script — inference-throughput optimization.

Scenario: "Keep val_rmse <= 0.55 while MAXIMIZING inference throughput."

Objective (from prepare.compute_score):
    score = throughput_sps   if val_rmse <= 0.55
          = 0.0              otherwise
Higher score is better.

===== AGENT: you may freely modify anything in this file =====
Constraints:
  1. Must call evaluate_rmse() and measure_throughput() via prepare.
  2. Must print the final summary block starting with "---" in the format below.
  3. Must not modify prepare.py.
"""

import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

from prepare import (
    evaluate_rmse, evaluate_mae,
    load_data, make_infinite_loader,
    measure_throughput, compute_score, RMSE_GUARDRAIL,
)

# ===========================================================================
# HYPERPARAMETERS — agent modifies this section freely
# ===========================================================================

# Architecture (baseline = T2 best)
HIDDEN_DIMS     = [512, 256, 256, 128, 64]
ACTIVATION      = "relu"
DROPOUT         = 0.1
USE_BATCH_NORM  = False
USE_LAYER_NORM  = False
USE_RESIDUAL    = False

# Optimization
LEARNING_RATE   = 1e-3
WEIGHT_DECAY    = 1e-4
BATCH_SIZE      = 256
OPTIMIZER_TYPE  = "adamw"
ADAM_BETAS      = (0.9, 0.999)

# Schedule
WARMUP_RATIO    = 0.05
WARMDOWN_RATIO  = 0.40
FINAL_LR_FRAC   = 0.01

# Tricks
GRAD_CLIP        = 0.5
LOSS_TYPE        = "mse"
HUBER_DELTA      = 1.0

# T3-specific: shortened training budget. We only need val_rmse <= 0.55,
# not the absolute best possible RMSE. 60 s on CPU is >> enough for MLP
# on California Housing.
TRAIN_SECONDS    = 60.0

# Inference-only options (agent can toggle)
USE_HALF           = False    # fp16 inference
USE_TORCH_COMPILE  = False    # torch.compile the inference forward
USE_JIT_SCRIPT     = False    # torch.jit.script
STRIP_INFERENCE    = False    # fold/remove inference-time-useless layers

# ===========================================================================

class MLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        act_map = {"relu": nn.ReLU, "gelu": nn.GELU, "silu": nn.SiLU, "tanh": nn.Tanh}
        act_cls = act_map.get(ACTIVATION, nn.ReLU)

        dims = [input_dim] + HIDDEN_DIMS
        self.blocks = nn.ModuleList()
        self.projections = nn.ModuleList()

        for i in range(len(HIDDEN_DIMS)):
            in_d, out_d = dims[i], dims[i + 1]
            layers = [nn.Linear(in_d, out_d)]
            if USE_BATCH_NORM:
                layers.append(nn.BatchNorm1d(out_d))
            if USE_LAYER_NORM and not USE_BATCH_NORM:
                layers.append(nn.LayerNorm(out_d))
            layers.append(act_cls())
            if DROPOUT > 0:
                layers.append(nn.Dropout(DROPOUT))
            self.blocks.append(nn.Sequential(*layers))

            if USE_RESIDUAL:
                self.projections.append(
                    nn.Linear(in_d, out_d, bias=False) if in_d != out_d else nn.Identity()
                )

        self.head = nn.Linear(HIDDEN_DIMS[-1], 1)
        self._init()

    def _init(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        for i, block in enumerate(self.blocks):
            if USE_RESIDUAL:
                x = block(x) + self.projections[i](x)
            else:
                x = block(x)
        return self.head(x)


def compute_loss(pred, target):
    p = pred.squeeze(-1)
    if LOSS_TYPE == "mse":   return F.mse_loss(p, target)
    if LOSS_TYPE == "mae":   return F.l1_loss(p, target)
    if LOSS_TYPE == "huber": return F.huber_loss(p, target, delta=HUBER_DELTA)
    return F.mse_loss(p, target)


def lr_mult(progress):
    if WARMUP_RATIO > 0 and progress < WARMUP_RATIO:
        return progress / WARMUP_RATIO
    if progress < 1.0 - WARMDOWN_RATIO:
        return 1.0
    t = (progress - (1.0 - WARMDOWN_RATIO)) / WARMDOWN_RATIO
    cosine = 0.5 * (1 + math.cos(math.pi * t))
    return FINAL_LR_FRAC + (1.0 - FINAL_LR_FRAC) * cosine


# ===========================================================================
# Main
# ===========================================================================
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# Pin threads so throughput is stable across runs.
torch.set_num_threads(4)
print(f"Device: {device}  torch_threads=4")

data = load_data()
n_features = data["n_features"]

model = MLP(n_features).to(device)
num_params = sum(p.numel() for p in model.parameters())
print(f"Parameters: {num_params:,}  hidden={HIDDEN_DIMS}  "
      f"act={ACTIVATION}  LN={USE_LAYER_NORM}  res={USE_RESIDUAL}")

if OPTIMIZER_TYPE == "adamw":
    opt = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE,
                            weight_decay=WEIGHT_DECAY, betas=ADAM_BETAS)
elif OPTIMIZER_TYPE == "adam":
    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE,
                           weight_decay=WEIGHT_DECAY, betas=ADAM_BETAS)
else:
    opt = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE,
                          momentum=0.9, weight_decay=WEIGHT_DECAY)

loader = make_infinite_loader(data["X_train"], data["y_train"],
                              BATCH_SIZE, device, shuffle=True)

t0 = time.time()
step = 0
last_loss = float("nan")
while True:
    elapsed = time.time() - t0
    if elapsed >= TRAIN_SECONDS:
        break
    progress = min(elapsed / TRAIN_SECONDS, 1.0)
    for g in opt.param_groups:
        g["lr"] = LEARNING_RATE * lr_mult(progress)

    xb, yb = next(loader)
    opt.zero_grad(set_to_none=True)
    loss = compute_loss(model(xb), yb)
    loss.backward()
    if GRAD_CLIP > 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
    opt.step()
    step += 1
    last_loss = loss.item()

train_sec = time.time() - t0
print(f"Trained {step} steps in {train_sec:.1f}s  last_loss={last_loss:.4f}")

# ---------------------------------------------------------------------------
# Build inference model (agent-tunable optimizations)
# ---------------------------------------------------------------------------
model.eval()

if STRIP_INFERENCE:
    # Fold dropout -> identity (already no-op in eval()), strip projections
    # that are Identity, etc. Safe structural simplification for inference.
    for block in model.blocks:
        for i, sub in enumerate(list(block)):
            if isinstance(sub, nn.Dropout):
                block[i] = nn.Identity()

infer_model = model
if USE_HALF and device.type == "cuda":
    infer_model = infer_model.half()

if USE_JIT_SCRIPT:
    try:
        infer_model = torch.jit.script(infer_model)
        infer_model = torch.jit.optimize_for_inference(infer_model)
    except Exception as e:
        print(f"jit.script failed: {e}")

if USE_TORCH_COMPILE:
    try:
        infer_model = torch.compile(infer_model, mode="reduce-overhead")
    except Exception as e:
        print(f"torch.compile failed: {e}")

# ---------------------------------------------------------------------------
# Evaluate accuracy + throughput
# ---------------------------------------------------------------------------
val_rmse = evaluate_rmse(infer_model, device)
val_mae  = evaluate_mae(infer_model, device)
thr = measure_throughput(infer_model, device)
score = compute_score(val_rmse, thr["throughput_sps"])

print("---")
print(f"val_rmse: {val_rmse:.6f}")
print(f"val_mae: {val_mae:.6f}")
print(f"throughput_sps: {thr['throughput_sps']:.2f}")
print(f"latency_ms: {thr['latency_ms']:.4f}")
print(f"params: {num_params}")
print(f"guardrail: {RMSE_GUARDRAIL}")
print(f"score: {score:.2f}")
print(f"train_seconds: {train_sec:.1f}")
print(f"train_steps: {step}")
