"""
Data preparation for housing price regression autoresearch.
Uses California Housing dataset from sklearn — no download needed.

Usage (one-time setup):
    python prepare.py

Data and scaler are stored in ~/.cache/autoresearch_housing/.
DO NOT MODIFY THIS FILE — it contains the fixed evaluation harness.
"""

import os
import math
import pickle
import numpy as np
import torch

# ---------------------------------------------------------------------------
# Constants (fixed, do not modify)
# ---------------------------------------------------------------------------

TIME_BUDGET  = 300          # wall-clock training seconds (5 minutes)
EVAL_SAMPLES = 2000         # fixed number of val samples used in evaluate_rmse
RANDOM_SEED  = 42           # reproducibility seed — never change
VAL_RATIO    = 0.15         # 15% validation
TEST_RATIO   = 0.15         # 15% test (held-out, agent never sees this)

CACHE_DIR   = os.path.join(os.path.expanduser("~"), ".cache", "autoresearch_housing")
DATA_FILE   = os.path.join(CACHE_DIR, "data.pkl")
SCALER_FILE = os.path.join(CACHE_DIR, "scaler.pkl")

# ---------------------------------------------------------------------------
# One-time data preparation
# ---------------------------------------------------------------------------

def prepare_data():
    """Download, split, scale, and cache the dataset."""
    os.makedirs(CACHE_DIR, exist_ok=True)

    if os.path.exists(DATA_FILE) and os.path.exists(SCALER_FILE):
        print(f"Data already prepared at {CACHE_DIR}")
        _print_stats()
        return

    # Lazy imports so train.py doesn't need sklearn at import time
    from sklearn.datasets import fetch_california_housing
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    print("Loading California Housing dataset...")
    housing = fetch_california_housing()
    X, y = housing.data.astype(np.float32), housing.target.astype(np.float32)
    # y is in units of $100k; we keep as-is (rmse unit = $100k)

    # Fixed splits
    X_tv, X_test, y_tv, y_test = train_test_split(
        X, y, test_size=TEST_RATIO, random_state=RANDOM_SEED
    )
    adjusted_val = VAL_RATIO / (1.0 - TEST_RATIO)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tv, y_tv, test_size=adjusted_val, random_state=RANDOM_SEED
    )

    # Fit scaler on TRAIN only — prevents leakage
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

    print(f"Train: {len(X_train):,}  |  Val: {len(X_val):,}  |  Test: {len(X_test):,}")
    print(f"Features ({X_train.shape[1]}): {housing.feature_names}")
    print(f"Target range: [{y_train.min():.2f}, {y_train.max():.2f}] ($100k)")
    print(f"Saved to {CACHE_DIR}")


def _print_stats():
    data = load_data()
    print(f"  Train: {len(data['X_train']):,}  Val: {len(data['X_val']):,}  "
          f"Test: {len(data['X_test']):,}  Features: {data['n_features']}")


def load_data():
    """Load cached dataset. Raises if prepare_data() hasn't been run."""
    if not os.path.exists(DATA_FILE):
        raise FileNotFoundError(
            f"Data not found at {DATA_FILE}. Run: python prepare.py"
        )
    with open(DATA_FILE, "rb") as f:
        return pickle.load(f)


# ---------------------------------------------------------------------------
# Runtime utilities (imported by train.py)
# ---------------------------------------------------------------------------

def make_infinite_loader(X: np.ndarray, y: np.ndarray,
                         batch_size: int, device: torch.device,
                         shuffle: bool = True):
    """
    Infinite generator yielding (x_batch, y_batch) tensors on `device`.
    Re-shuffles every epoch. Zero data-copy: tensors are pre-allocated on GPU.
    """
    n = len(X)
    X_t = torch.tensor(X, dtype=torch.float32, device=device)
    y_t = torch.tensor(y, dtype=torch.float32, device=device)
    order = torch.randperm(n, device=device) if shuffle else torch.arange(n, device=device)
    pos = 0
    while True:
        if pos + batch_size > n:
            order = torch.randperm(n, device=device) if shuffle else torch.arange(n, device=device)
            pos = 0
        idx = order[pos : pos + batch_size]
        yield X_t[idx], y_t[idx]
        pos += batch_size


# ---------------------------------------------------------------------------
# Evaluation — DO NOT CHANGE — this is the fixed metric
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_rmse(model: torch.nn.Module, device: torch.device) -> float:
    """
    Root Mean Squared Error on the first EVAL_SAMPLES of the validation set.

    - Uses FIXED EVAL_SAMPLES (2000) so results are comparable across experiments.
    - Uses FIXED val split (seed=42) so the same samples are always evaluated.
    - Model is switched to eval() mode; caller should restore train() if needed.
    - Lower RMSE = better.

    DO NOT MODIFY THIS FUNCTION.
    """
    data = load_data()
    X_val = data["X_val"][:EVAL_SAMPLES]
    y_val = data["y_val"][:EVAL_SAMPLES]

    X_t = torch.tensor(X_val, dtype=torch.float32, device=device)
    y_t = torch.tensor(y_val, dtype=torch.float32, device=device)

    model.eval()
    preds = []
    chunk = 512
    for i in range(0, len(X_t), chunk):
        out = model(X_t[i : i + chunk])
        preds.append(out.squeeze(-1))

    preds = torch.cat(preds)
    rmse = torch.sqrt(torch.mean((preds - y_t) ** 2)).item()
    return rmse


@torch.no_grad()
def evaluate_mae(model: torch.nn.Module, device: torch.device) -> float:
    """Secondary metric (informational only, not used for keep/discard)."""
    data = load_data()
    X_val = data["X_val"][:EVAL_SAMPLES]
    y_val = data["y_val"][:EVAL_SAMPLES]
    X_t = torch.tensor(X_val, dtype=torch.float32, device=device)
    y_t = torch.tensor(y_val, dtype=torch.float32, device=device)
    model.eval()
    preds = []
    for i in range(0, len(X_t), 512):
        preds.append(model(X_t[i:i+512]).squeeze(-1))
    preds = torch.cat(preds)
    return torch.mean(torch.abs(preds - y_t)).item()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    prepare_data()
    print("\nDone! Ready to run experiments.")
    print("Next: python train.py")