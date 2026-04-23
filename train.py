"""
Autoresearch regression training script.
Task  : California Housing — predict median house value ($100k)
Metric: val_rmse (lower is better)
Usage : python train.py > run.log 2>&1

===== AGENT: you may freely modify anything in this file =====
The only constraint is that the script must:
  1. Import and call evaluate_rmse() from prepare.py for the final metric.
  2. Print the final summary block starting with "---" in the exact format below.
  3. Exit with code 0 on success, 1 on unrecoverable failure.
"""

import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

from prepare import TIME_BUDGET, evaluate_rmse, evaluate_mae, load_data, make_infinite_loader

# ===========================================================================
# HYPERPARAMETERS — agent modifies this section freely
# ===========================================================================

# ── Model architecture ───────────────────────────────────────────────────────
HIDDEN_DIMS     = [512, 256, 256, 128, 64]  # list of hidden layer widths
ACTIVATION      = "relu"           # "relu" | "gelu" | "silu" | "tanh"
DROPOUT         = 0.1              # dropout probability (0 = disabled)
USE_BATCH_NORM  = False            # BatchNorm1d after each linear
USE_LAYER_NORM  = True             # LayerNorm after each linear (alt to BN)
USE_RESIDUAL    = True             # additive skip connections where dims match

# ── Optimization ─────────────────────────────────────────────────────────────
LEARNING_RATE   = 1e-3
WEIGHT_DECAY    = 1e-4
BATCH_SIZE      = 256
OPTIMIZER_TYPE  = "adamw"          # "adamw" | "adam" | "sgd" | "rmsprop"
ADAM_BETAS      = (0.9, 0.999)
SGD_MOMENTUM    = 0.9

# ── LR schedule ──────────────────────────────────────────────────────────────
WARMUP_RATIO    = 0.05             # fraction of TIME_BUDGET for linear warmup
WARMDOWN_RATIO  = 0.40             # fraction of TIME_BUDGET for cosine cooldown
FINAL_LR_FRAC   = 0.01            # final LR = LEARNING_RATE * FINAL_LR_FRAC

# ── Training tricks ───────────────────────────────────────────────────────────
GRAD_CLIP        = 0.5             # max gradient norm (0 = disabled)
LOSS_TYPE        = "mse"           # "mse" | "mae" | "huber" | "log_cosh"
HUBER_DELTA      = 1.0             # delta for Huber loss
MIXED_PRECISION  = False           # True = bfloat16 autocast (GPU only)
INPUT_NOISE_STD  = 0.0             # Gaussian noise augmentation on inputs (0=off)
LABEL_SMOOTHING  = 0.0             # soft-target smoothing (0=off, e.g. 0.05)
USE_EMA          = False           # exponential moving average of weights
EMA_DECAY        = 0.999

# ===========================================================================
# Model definition — agent may redesign this class entirely
# ===========================================================================

class MLP(nn.Module):
    """Configurable feedforward network for tabular regression."""

    def __init__(self, input_dim: int):
        super().__init__()

        act_map = {
            "relu":  nn.ReLU,
            "gelu":  nn.GELU,
            "silu":  nn.SiLU,
            "tanh":  nn.Tanh,
        }
        act_cls = act_map.get(ACTIVATION, nn.ReLU)

        dims = [input_dim] + HIDDEN_DIMS
        self.blocks = nn.ModuleList()
        self.projections = nn.ModuleList()  # for residual when dims differ

        for i in range(len(HIDDEN_DIMS)):
            in_d, out_d = dims[i], dims[i + 1]
            block_layers: list[nn.Module] = [nn.Linear(in_d, out_d)]
            if USE_BATCH_NORM:
                block_layers.append(nn.BatchNorm1d(out_d))
            if USE_LAYER_NORM and not USE_BATCH_NORM:
                block_layers.append(nn.LayerNorm(out_d))
            block_layers.append(act_cls())
            if DROPOUT > 0:
                block_layers.append(nn.Dropout(DROPOUT))
            self.blocks.append(nn.Sequential(*block_layers))

            # residual projection
            if USE_RESIDUAL:
                self.projections.append(
                    nn.Linear(in_d, out_d, bias=False) if in_d != out_d
                    else nn.Identity()
                )

        self.head = nn.Linear(HIDDEN_DIMS[-1], 1)

        # Weight init
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i, block in enumerate(self.blocks):
            if USE_RESIDUAL:
                x = block(x) + self.projections[i](x)
            else:
                x = block(x)
        return self.head(x)


# ===========================================================================
# Loss — agent may replace or extend
# ===========================================================================

def compute_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    p = pred.squeeze(-1)
    t = target

    if LABEL_SMOOTHING > 0:
        # Soft regression target: blend with local mean
        t = (1 - LABEL_SMOOTHING) * t + LABEL_SMOOTHING * t.mean()

    if LOSS_TYPE == "mse":
        return F.mse_loss(p, t)
    elif LOSS_TYPE == "mae":
        return F.l1_loss(p, t)
    elif LOSS_TYPE == "huber":
        return F.huber_loss(p, t, delta=HUBER_DELTA)
    elif LOSS_TYPE == "log_cosh":
        diff = p - t
        return torch.mean(diff + F.softplus(-2 * diff) - math.log(2))
    else:
        return F.mse_loss(p, t)


# ===========================================================================
# LR schedule
# ===========================================================================

def get_lr_multiplier(progress: float) -> float:
    """Warmup → flat → cosine cooldown."""
    if WARMUP_RATIO > 0 and progress < WARMUP_RATIO:
        return progress / WARMUP_RATIO
    elif progress < 1.0 - WARMDOWN_RATIO:
        return 1.0
    else:
        # cosine decay
        t = (progress - (1.0 - WARMDOWN_RATIO)) / WARMDOWN_RATIO
        cosine = 0.5 * (1 + math.cos(math.pi * t))
        return FINAL_LR_FRAC + (1.0 - FINAL_LR_FRAC) * cosine


# ===========================================================================
# EMA helper
# ===========================================================================

class EMA:
    def __init__(self, model: nn.Module, decay: float):
        self.decay = decay
        self.shadow = {k: v.clone().float() for k, v in model.state_dict().items()}

    def update(self, model: nn.Module):
        for k, v in model.state_dict().items():
            self.shadow[k] = self.decay * self.shadow[k] + (1 - self.decay) * v.float()

    def apply(self, model: nn.Module):
        model.load_state_dict(
            {k: v.to(next(model.parameters()).dtype) for k, v in self.shadow.items()}
        )


# ===========================================================================
# Setup
# ===========================================================================

t_start = time.time()
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

data = load_data()
n_features = data["n_features"]
print(f"n_features={n_features}  train={len(data['X_train']):,}  "
      f"val={len(data['X_val']):,}  test={len(data['X_test']):,}")

model = MLP(input_dim=n_features).to(device)
num_params = sum(p.numel() for p in model.parameters())
print(f"Parameters: {num_params:,}")
print(f"Config: hidden={HIDDEN_DIMS}  act={ACTIVATION}  drop={DROPOUT}  "
      f"bn={USE_BATCH_NORM}  res={USE_RESIDUAL}  loss={LOSS_TYPE}")

# Optimizer
_opt_params = dict(lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
if OPTIMIZER_TYPE == "adamw":
    optimizer = torch.optim.AdamW(model.parameters(), betas=ADAM_BETAS, **_opt_params)
elif OPTIMIZER_TYPE == "adam":
    optimizer = torch.optim.Adam(model.parameters(), betas=ADAM_BETAS, **_opt_params)
elif OPTIMIZER_TYPE == "sgd":
    optimizer = torch.optim.SGD(model.parameters(), momentum=SGD_MOMENTUM, **_opt_params)
elif OPTIMIZER_TYPE == "rmsprop":
    optimizer = torch.optim.RMSprop(model.parameters(), **_opt_params)
else:
    optimizer = torch.optim.AdamW(model.parameters(), **_opt_params)

for g in optimizer.param_groups:
    g["initial_lr"] = g["lr"]

train_loader = make_infinite_loader(
    data["X_train"], data["y_train"],
    batch_size=BATCH_SIZE, device=device, shuffle=True
)

ema = EMA(model, EMA_DECAY) if USE_EMA else None

# Mixed precision
if MIXED_PRECISION and device.type == "cuda":
    amp_ctx = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
    grad_scaler = torch.cuda.amp.GradScaler()
else:
    import contextlib
    amp_ctx = contextlib.nullcontext()
    grad_scaler = None

print(f"Time budget: {TIME_BUDGET}s  |  batch_size={BATCH_SIZE}  "
      f"lr={LEARNING_RATE}  wd={WEIGHT_DECAY}  optim={OPTIMIZER_TYPE}")

# ===========================================================================
# Training loop
# ===========================================================================

t_start_training = time.time()
total_training_time = 0.0
step = 0
smooth_loss = 0.0
WARMUP_STEPS = 10  # skip first N steps from time accounting (compilation etc.)

while True:
    t0 = time.time()

    x_b, y_b = next(train_loader)

    # Optional input noise augmentation
    if INPUT_NOISE_STD > 0 and model.training:
        x_b = x_b + torch.randn_like(x_b) * INPUT_NOISE_STD

    model.train()
    optimizer.zero_grad(set_to_none=True)

    with amp_ctx:
        pred = model(x_b)
        loss = compute_loss(pred, y_b)

    # ── Backward ──
    if grad_scaler is not None:
        grad_scaler.scale(loss).backward()
        if GRAD_CLIP > 0:
            grad_scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        grad_scaler.step(optimizer)
        grad_scaler.update()
    else:
        loss.backward()
        if GRAD_CLIP > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()

    if ema is not None:
        ema.update(model)

    loss_f = loss.item()

    # ── Fast fail ──
    if math.isnan(loss_f) or loss_f > 1e7:
        print("FAIL: NaN or exploding loss detected")
        exit(1)

    t1 = time.time()
    dt = t1 - t0

    if step >= WARMUP_STEPS:
        total_training_time += dt

    # ── LR schedule ──
    progress = min(total_training_time / TIME_BUDGET, 1.0)
    lrm = get_lr_multiplier(progress)
    for g in optimizer.param_groups:
        g["lr"] = g["initial_lr"] * lrm

    # ── Logging ──
    ema_beta = 0.98
    smooth_loss = ema_beta * smooth_loss + (1 - ema_beta) * loss_f
    debiased = smooth_loss / (1 - ema_beta ** (step + 1))

    if step % 200 == 0:
        pct = 100 * progress
        rem = max(0.0, TIME_BUDGET - total_training_time)
        print(f"step {step:06d} ({pct:5.1f}%) | "
              f"train_loss={debiased:.5f} | "
              f"lr={g['lr']:.2e} | "
              f"remaining={rem:.0f}s")

    step += 1

    if step >= WARMUP_STEPS and total_training_time >= TIME_BUDGET:
        break

print()

# ===========================================================================
# Final evaluation
# ===========================================================================

# If EMA was used, apply shadow weights for eval
if ema is not None:
    ema.apply(model)

model.eval()
val_rmse = evaluate_rmse(model, device)
val_mae  = evaluate_mae(model, device)

t_end = time.time()
peak_mem_mb = torch.cuda.max_memory_allocated() / 1024 / 1024 if device.type == "cuda" else 0.0

# ===========================================================================
# Summary — MUST keep this exact format (agent greps for these keys)
# ===========================================================================
print("---")
print(f"val_rmse:         {val_rmse:.6f}")
print(f"val_mae:          {val_mae:.6f}")
print(f"training_seconds: {total_training_time:.1f}")
print(f"total_seconds:    {t_end - t_start:.1f}")
print(f"peak_mem_mb:      {peak_mem_mb:.1f}")
print(f"num_steps:        {step}")
print(f"num_params:       {num_params}")
print(f"hidden_dims:      {HIDDEN_DIMS}")
print(f"activation:       {ACTIVATION}")
print(f"dropout:          {DROPOUT}")
print(f"batch_size:       {BATCH_SIZE}")
print(f"learning_rate:    {LEARNING_RATE}")
print(f"optimizer:        {OPTIMIZER_TYPE}")
print(f"loss_type:        {LOSS_TYPE}")
print(f"use_ema:          {USE_EMA}")