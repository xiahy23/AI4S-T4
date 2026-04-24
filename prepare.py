"""
Data preparation + T3 evaluation harness (California Housing).

Read-only for the agent. Contains:
  * The original T2 data pipeline (load_data, evaluate_rmse, evaluate_mae, ...).
  * The T3 throughput harness (measure_throughput, compute_score) — this
    defines the fixed objective function for the "accuracy-guarded
    inference throughput" scenario.

Scenario T3 objective (higher is better):
    score = throughput_sps   if val_rmse <= RMSE_GUARDRAIL
          = 0.0              otherwise

DO NOT MODIFY THIS FILE — it is the fixed evaluation harness.
"""

import os
import gc
import time
import math
import pickle
import numpy as np
import torch

# ---------------------------------------------------------------------------
# Constants (fixed, do not modify)
# ---------------------------------------------------------------------------

TIME_BUDGET  = 300          # wall-clock training seconds (5 minutes) — cap
EVAL_SAMPLES = 2000         # fixed number of val samples used in evaluate_rmse
RANDOM_SEED  = 42
VAL_RATIO    = 0.15
TEST_RATIO   = 0.15

CACHE_DIR   = os.path.join(os.path.expanduser("~"), ".cache", "autoresearch_housing")
DATA_FILE   = os.path.join(CACHE_DIR, "data.pkl")
SCALER_FILE = os.path.join(CACHE_DIR, "scaler.pkl")

# ---------------------------------------------------------------------------
# T3 constants — FROZEN. Changing any of these invalidates the leaderboard.
# ---------------------------------------------------------------------------

RMSE_GUARDRAIL   = 0.55      # hard accuracy constraint; T2 best was ~0.499
THR_BATCH_SIZE   = 512       # fixed batch size for throughput measurement
THR_WARMUP_ITERS = 20        # discarded to warm caches / JIT
THR_TIMED_ITERS  = 200       # timed forward passes; report mean
THR_EVAL_SAMPLES = 2048      # pool of val samples drawn for batches


# ---------------------------------------------------------------------------
# One-time data preparation
# ---------------------------------------------------------------------------

def prepare_data():
    os.makedirs(CACHE_DIR, exist_ok=True)
    if os.path.exists(DATA_FILE) and os.path.exists(SCALER_FILE):
        print(f"Data already prepared at {CACHE_DIR}")
        _print_stats()
        return

    from sklearn.datasets import fetch_california_housing
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    housing = fetch_california_housing()
    X, y = housing.data.astype(np.float32), housing.target.astype(np.float32)

    X_tv, X_test, y_tv, y_test = train_test_split(
        X, y, test_size=TEST_RATIO, random_state=RANDOM_SEED
    )
    adjusted_val = VAL_RATIO / (1.0 - TEST_RATIO)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tv, y_tv, test_size=adjusted_val, random_state=RANDOM_SEED
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_val   = scaler.transform(X_val).astype(np.float32)
    X_test  = scaler.transform(X_test).astype(np.float32)

    data = dict(
        X_train=X_train, y_train=y_train,
        X_val=X_val,     y_val=y_val,
        X_test=X_test,   y_test=y_test,
        feature_names=list(housing.feature_names),
        n_features=X_train.shape[1],
    )
    with open(DATA_FILE,   "wb") as f: pickle.dump(data,   f)
    with open(SCALER_FILE, "wb") as f: pickle.dump(scaler, f)
    print(f"Train: {len(X_train):,}  Val: {len(X_val):,}  Test: {len(X_test):,}")


def _print_stats():
    d = load_data()
    print(f"  Train: {len(d['X_train']):,}  Val: {len(d['X_val']):,}  "
          f"Test: {len(d['X_test']):,}  Features: {d['n_features']}")


def load_data():
    if not os.path.exists(DATA_FILE):
        raise FileNotFoundError(f"Data not found at {DATA_FILE}. Run: python prepare.py")
    with open(DATA_FILE, "rb") as f:
        return pickle.load(f)


def make_infinite_loader(X, y, batch_size, device, shuffle=True):
    n = len(X)
    X_t = torch.tensor(X, dtype=torch.float32, device=device)
    y_t = torch.tensor(y, dtype=torch.float32, device=device)
    order = torch.randperm(n, device=device) if shuffle else torch.arange(n, device=device)
    pos = 0
    while True:
        if pos + batch_size > n:
            order = torch.randperm(n, device=device) if shuffle else torch.arange(n, device=device)
            pos = 0
        idx = order[pos:pos + batch_size]
        yield X_t[idx], y_t[idx]
        pos += batch_size


# ---------------------------------------------------------------------------
# Accuracy metrics — frozen (inherited from T2)
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_rmse(model, device):
    d = load_data()
    X_val = d["X_val"][:EVAL_SAMPLES]; y_val = d["y_val"][:EVAL_SAMPLES]
    X_t = torch.tensor(X_val, dtype=torch.float32, device=device)
    y_t = torch.tensor(y_val, dtype=torch.float32, device=device)
    model.eval()
    preds = []
    for i in range(0, len(X_t), 512):
        preds.append(model(X_t[i:i + 512]).squeeze(-1).float())
    preds = torch.cat(preds)
    return torch.sqrt(torch.mean((preds - y_t) ** 2)).item()


@torch.no_grad()
def evaluate_mae(model, device):
    d = load_data()
    X_val = d["X_val"][:EVAL_SAMPLES]; y_val = d["y_val"][:EVAL_SAMPLES]
    X_t = torch.tensor(X_val, dtype=torch.float32, device=device)
    y_t = torch.tensor(y_val, dtype=torch.float32, device=device)
    model.eval()
    preds = []
    for i in range(0, len(X_t), 512):
        preds.append(model(X_t[i:i + 512]).squeeze(-1).float())
    preds = torch.cat(preds)
    return torch.mean(torch.abs(preds - y_t)).item()


# ---------------------------------------------------------------------------
# T3 — inference throughput benchmark + scoring (NEW)
# ---------------------------------------------------------------------------

@torch.no_grad()
def measure_throughput(model, device):
    """
    Deterministic inference-throughput benchmark.

    Protocol (frozen):
      * Draw THR_EVAL_SAMPLES from the val split (same seed as RMSE).
      * Transfer ONCE to `device`, outside the timed region.
      * Run THR_WARMUP_ITERS forward passes on batches of THR_BATCH_SIZE
        (sampled sequentially with wrap-around) — not timed.
      * Run THR_TIMED_ITERS forward passes — timed with perf_counter.
        CUDA syncs before start/stop when device is cuda.
      * throughput_sps = (THR_TIMED_ITERS * THR_BATCH_SIZE) / elapsed
      * latency_ms     = elapsed / THR_TIMED_ITERS * 1000
    """
    d = load_data()
    X = d["X_val"][:THR_EVAL_SAMPLES]
    X_t = torch.tensor(X, dtype=torch.float32, device=device)

    n = X_t.shape[0]
    starts = [(i * THR_BATCH_SIZE) % n
              for i in range(THR_WARMUP_ITERS + THR_TIMED_ITERS)]

    model.eval()
    # warmup
    for s in starts[:THR_WARMUP_ITERS]:
        end = s + THR_BATCH_SIZE
        xb = X_t[s:end] if end <= n else torch.cat([X_t[s:], X_t[:end - n]], 0)
        _ = model(xb)
    if device.type == "cuda":
        torch.cuda.synchronize()

    gc.collect()
    t0 = time.perf_counter()
    for s in starts[THR_WARMUP_ITERS:]:
        end = s + THR_BATCH_SIZE
        xb = X_t[s:end] if end <= n else torch.cat([X_t[s:], X_t[:end - n]], 0)
        _ = model(xb)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    return dict(
        throughput_sps = (THR_TIMED_ITERS * THR_BATCH_SIZE) / elapsed,
        latency_ms     = elapsed / THR_TIMED_ITERS * 1000.0,
        batches_run    = THR_TIMED_ITERS,
    )


def compute_score(val_rmse, throughput_sps):
    """T3 objective. Higher = better. 0.0 if accuracy guardrail violated."""
    if not np.isfinite(val_rmse) or val_rmse > RMSE_GUARDRAIL:
        return 0.0
    return float(throughput_sps)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    prepare_data()
    print("Done.")
