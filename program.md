# autoresearch — T3: accuracy-guarded inference throughput

Autonomous research agent. Your job: **MAXIMIZE inference throughput** on
the California Housing regression model **while keeping `val_rmse <= 0.55`**.

This is scenario T3 of the homework: "applications of autoresearch beyond
pure model-quality optimization."

---

## Objective (fixed, see `prepare.py`)

```
score = throughput_sps   if val_rmse <= 0.55
      = 0.0              otherwise
```

- Higher `score` is better.
- `val_rmse` is measured exactly as in T2 (same 2000-sample split, same seed).
- `throughput_sps` = forward-pass samples/sec on CPU with batch=512, warmup=20,
  timed-iters=200, threads fixed to 4. See `prepare.measure_throughput`.
- The T2 best config (5-layer MLP, LN+residual) reaches `val_rmse ≈ 0.499` —
  well under the 0.55 guardrail, so there is plenty of slack to trade accuracy
  for speed.

---

## Setup (once per run)

1. Branch: `autoresearch/t3-throughput` (already on it).
2. Verify data cache: `~/.cache/autoresearch_housing/data.pkl`.
   If missing: `python prepare.py`.
3. `results.tsv` header is already written (columns below).

---

## What you CAN change (`train.py` only)

- `HIDDEN_DIMS`, depth, width — smaller nets are faster but may break guardrail.
- `USE_LAYER_NORM`, `USE_RESIDUAL`, `DROPOUT`, `USE_BATCH_NORM`.
- `ACTIVATION` (ReLU is cheapest on CPU).
- `USE_HALF` (only helps on CUDA — we're on CPU, probably no-op).
- `USE_JIT_SCRIPT`, `USE_TORCH_COMPILE` — graph-level optimizations.
- `STRIP_INFERENCE` — fold redundant inference layers.
- `BATCH_SIZE`, `LEARNING_RATE`, training schedule — only if needed to
  recover accuracy for a smaller/cheaper architecture.
- Optional: implement feature-pruning, weight-quantization, matmul fusion.

## What you CANNOT change

- `prepare.py` — read-only. `measure_throughput`, `evaluate_rmse`,
  `RMSE_GUARDRAIL`, `THR_BATCH_SIZE=512`, `THR_TIMED_ITERS=200` are frozen.
- The final `---` summary block in `train.py`.
- Training/eval seed (42). Number of CPU threads (4).

---

## Running an experiment

```bash
python train.py > run.log 2>&1
grep -E "^(val_rmse|throughput_sps|score|latency_ms|params):" run.log
```

If run exceeds **5 min**, kill it. Guardrail violation (`score: 0.00`) → `discard`.

---

## Logging format (`results.tsv`, tab-separated)

```
commit  val_rmse  throughput_sps  latency_ms  params  score  status  description
```

- `commit`: 7-char git hash
- `status`: `keep` (new best score), `discard` (worse or crash), `crash`
- Keep rule: new_score > best_score AND val_rmse <= 0.55.

---

## Search strategy hints

1. The MLP is tiny (≤ ~500k params). On CPU the dominant costs are:
   a. Python / torch dispatch overhead per op.
   b. `LayerNorm` (reduces → expensive on small tensors).
   c. Residual add + projection matmul.
2. Likely high-ROI moves: shrink depth/width, drop LayerNorm, drop residual,
   fuse via `torch.jit.script` + `optimize_for_inference`.
3. Guardrail of 0.55 is loose — you can afford substantial accuracy loss.
4. Always report **score**, not throughput alone — a model that violates
   the guardrail scores 0.
