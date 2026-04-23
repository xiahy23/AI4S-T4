# autoresearch — California Housing Regression

Autonomous ML research agent. Your job: minimize `val_rmse` on California Housing price prediction.
Lower val_rmse = better. The baseline is ~0.46 RMSE ($46k error on $100k-unit prices).

---

## Setup (do once per run)

1. **Agree on tag**: e.g. `apr21a`. Branch `autoresearch/<tag>` must NOT exist yet.
2. **Create branch**: `git checkout -b autoresearch/<tag>`
3. **Read these files completely** before touching anything:
   - `prepare.py` — fixed data pipeline & evaluation. Read-only.
   - `train.py` — the only file you edit.
4. **Verify data**: check `~/.cache/autoresearch_housing/data.pkl` exists.
   If not, tell the human: `python prepare.py`
5. **Create results.tsv** with header only (see format below).
6. **Confirm** to the human, then begin the experiment loop autonomously.

---

## What you CAN change (train.py only)

Everything in `train.py` is fair game:

| Category | Examples |
|---|---|
| **Hyperparameters** | `LEARNING_RATE`, `BATCH_SIZE`, `WEIGHT_DECAY`, `DROPOUT`, `WARMUP_RATIO`, `WARMDOWN_RATIO` |
| **Model architecture** | `HIDDEN_DIMS`, `ACTIVATION`, `USE_BATCH_NORM`, `USE_LAYER_NORM`, `USE_RESIDUAL` |
| **Optimizer** | `OPTIMIZER_TYPE` (adamw/adam/sgd/rmsprop), `ADAM_BETAS`, `SGD_MOMENTUM` |
| **Training tricks** | `GRAD_CLIP`, `LOSS_TYPE` (mse/mae/huber/log_cosh), `INPUT_NOISE_STD`, `USE_EMA`, `MIXED_PRECISION` |
| **MLP class** | Add new layers, attention, skip connections, feature crossing, etc. |
| **Training loop** | Gradient accumulation, custom schedules, cyclical LR, etc. |

**Search space guidance** (not exhaustive — be creative):
- LR: 3e-4, 5e-4, 2e-3, 5e-3, 1e-2
- Batch size: 128, 512, 1024, 2048
- Hidden dims: [512,512], [256,256,256], [512,256,128,64], [1024,512,256,128]
- Activations: relu, gelu, silu
- Try: BatchNorm ON vs OFF, LayerNorm, residual connections
- Try: Huber loss (delta=0.5/1.0/2.0), log-cosh loss
- Try: Input noise augmentation (std=0.01–0.05)
- Try: EMA of weights (decay=0.99, 0.999)
- Try: Weight decay sweep (0, 1e-5, 1e-4, 1e-3)
- Try: Deeper networks (6–8 layers), wider networks (1024 units)
- Try: Feature crossing (add x_i * x_j as extra inputs in forward())

---

## What you CANNOT change

- `prepare.py` — read-only. The `evaluate_rmse()` function is ground truth.
- The final summary print block in `train.py` — format must be preserved.
- Install packages not already available (numpy, torch, sklearn are available).
- Hardcode validation answers or overfit to the fixed val set.

---

## Running an experiment

```bash
python train.py > run.log 2>&1
```

Extract result:
```bash
grep "^val_rmse:" run.log
```

If grep returns empty → the run crashed. Diagnose:
```bash
tail -n 60 run.log
```

Timeout: if a run exceeds **10 minutes**, kill it (`kill <pid>`) and treat as crash.

---

## Logging format (results.tsv — tab-separated, NOT comma)

Header:
```
commit\tval_rmse\tval_mae\tstatus\tdescription
```

Columns:
1. `commit` — 7-char git hash
2. `val_rmse` — float (use `9.999999` for crashes)
3. `val_mae` — float (use `9.999999` for crashes)
4. `status` — `keep` | `discard` | `crash`
5. `description` — brief English description of the change

Example:
```
commit	val_rmse	val_mae	status	description
a1b2c3d	0.461234	0.312100	keep	baseline
b2c3d4e	0.443210	0.299800	keep	wider hidden [512,512,256]
c3d4e5f	0.498000	0.340000	discard	MAE loss — worse than MSE
d4e5f6g	9.999999	9.999999	crash	8-layer MLP — OOM on CPU
e5f6g7h	0.438500	0.296000	keep	gelu activation + input noise 0.02
```

**Do NOT git-commit results.tsv** — keep it untracked.

---

## The experiment loop

```
LOOP FOREVER:

1. Inspect current git state (branch, last commit)
2. Propose ONE clear experimental change to train.py
   - Prefer changes with clear hypothesis: "wider network → more capacity → lower RMSE"
   - Change ONE thing at a time for interpretability
3. Edit train.py
4. git add train.py && git commit -m "exp: <brief description>"
5. python train.py > run.log 2>&1
6. grep "^val_rmse:" run.log
   → empty? → CRASHED → tail -n 60 run.log → diagnose
     - Trivial fix (typo, import)? Fix + rerun
     - Fundamental problem? Mark crash, git reset --hard HEAD~1, continue
7. Log to results.tsv
8. val_rmse IMPROVED (lower than previous best)?
   → KEEP: stay on this commit, update "current best"
   val_rmse same or worse?
   → DISCARD: git reset --hard HEAD~1
9. GOTO 1
```

**Decision rule**: `keep` if new `val_rmse < current_best_val_rmse - 0.0005`
(the 0.0005 threshold avoids keeping noise-level improvements)

**Simplicity rule**: if two experiments tie (difference < 0.001), keep the simpler one.

**NEVER STOP**: Do NOT ask "should I continue?". Do NOT pause between experiments.
Run continuously. The human may be asleep. You are autonomous.

---

## Failure handling

| Situation | Action |
|---|---|
| NaN loss | Mark crash. Check LR (too high?), gradient clipping. Revert. |
| Loss > 100 at step 0 | Mark crash. Likely weight init or architecture bug. Revert. |
| Run > 10min | Kill. Mark crash. Architecture too large or infinite loop. Revert. |
| val_rmse > 1.5 | Mark discard (sanity threshold — random baseline ≈ 1.15). |
| Import error | Fix if trivial (one line). Otherwise revert. |
| CUDA OOM | Mark crash. Reduce BATCH_SIZE or HIDDEN_DIMS. Revert. |

---

## Progress tracking

After every 5 experiments, print a brief summary:
```
=== Progress after N experiments ===
Best val_rmse so far: X.XXXXXX (commit XXXXXXX)
Improvement over baseline: X.X%
Kept: N  Discarded: N  Crashed: N
```

---

## Stopping condition

**There is no stopping condition.** Run until the human interrupts you.
If you believe you've exhausted obvious improvements, try more creative ideas
(feature crossing, custom architectures, novel loss functions).