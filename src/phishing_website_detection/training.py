"""Shared data preparation, training and evaluation for the model notebooks.

Every training notebook in `training/` calls these functions, so all models see exactly
the same split, features and training procedure. Each run is saved to its own folder,
`models/<run name>/`, so adding a new model never requires retraining the others:

    models/<run name>/
        weights.pt        best weights (by validation PR-AUC, the early-stopping metric)
        results.json      test metrics, threshold, config, preprocessing settings
        history.csv       per-epoch loss / accuracy / F1
        test_probs.npy    test-set phishing probabilities (for PR curves in compare_models.ipynb)
        y_test.npy        test labels
        train_log.txt     training progress, written while training runs
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from scipy import sparse
from torch import nn

from .models import CHAR2ID, UNK

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "dataset" / "processed_dataset.csv"
RUNS_DIR = PROJECT_ROOT / "models"

NON_FEATURE_COLS = ("url", "url_norm", "type", "label", "registered_domain", "tld", "split")
BINARY = [
    "is_ip", "has_port", "is_shortener", "has_double_slash_in_path",
    "brand_in_subdomain_or_path", "url_decoded_changed",
]
RATIO_OR_ENTROPY = ["digit_ratio", "host_digit_ratio", "host_entropy", "url_entropy"]


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class Config:
    quick_run: bool = False          # True: train/evaluate on a random sample
    quick_train_rows: int = 50_000   # sampled from the training split (before validation is carved out)
    quick_test_rows: int = 10_000
    quick_max_epochs: int = 5
    max_len: int = 200               # characters kept per URL (median is ~45)
    batch_size: int = 512
    max_epochs: int = 20
    patience: int = 6                # early stopping: stop after this many epochs without a validation PR-AUC improvement
    lr: float = 1e-3                 # was 2e-3: validation loss jumped around between epochs
    lr_patience: int = 2             # halve the learning rate after this many epochs without improvement
    lr_factor: float = 0.5
    weight_decay: float = 1e-2       # was 1e-4: stronger AdamW weight decay against overfitting
    label_smoothing: float = 0.05    # training targets 0/1 -> 0.025/0.975, discourages over-confidence
    random_state: int = 42
    runs_dir: str = str(RUNS_DIR)

    @property
    def epochs(self) -> int:
        return self.quick_max_epochs if self.quick_run else self.max_epochs


def get_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

@dataclass
class Split:
    X: np.ndarray       # (N, max_len) uint8 character ids
    L: np.ndarray       # (N,) true URL lengths (after truncation)
    F: np.ndarray       # (N, n_features) float32 numeric features
    y: np.ndarray       # (N,) float32 labels, 1 = phishing
    urls: pd.Series     # normalized URLs, for inspecting predictions
    T: sparse.csr_matrix | None = None  # (N, n_tfidf) TF-IDF char n-grams, only with prepare_data(tfidf=True)

    def __len__(self) -> int:
        return len(self.y)


@dataclass
class Data:
    train: Split
    val: Split
    test: Split
    n_features: int
    meta: dict          # feature lists, TLDs, scaler parameters: needed to apply a model to new URLs
    n_tfidf: int = 0    # TF-IDF vocabulary size (0 when TF-IDF is not prepared)
    tfidf_vectorizer: TfidfVectorizer | None = None


def encode_urls(urls: pd.Series, max_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Map each URL to character ids (see models/encoder.py), padded/truncated to max_len."""
    codes = np.zeros((len(urls), max_len), dtype=np.uint8)
    lengths = np.zeros(len(urls), dtype=np.int64)
    for i, url in enumerate(urls):
        ids = [CHAR2ID.get(ch, UNK) for ch in url[:max_len]] or [UNK]  # never empty
        codes[i, : len(ids)] = ids
        lengths[i] = len(ids)
    return codes, lengths


def prepare_data(config: Config, verbose: bool = True, tfidf: bool = False) -> Data:
    """Load processed_dataset.csv, carve out a validation set, scale features and encode URLs.

    Deterministic for a given config, so every notebook gets the identical split.

    tfidf=True also builds TF-IDF character 3-5-gram features (same settings as
    preprocessing.ipynb). The vectorizer is fit on this function's training rows only,
    so the validation and test sets stay unseen.
    """
    df = pd.read_csv(DATA_PATH, keep_default_na=False, na_values=[])
    df["url_norm"] = df["url_norm"].astype(str)
    train_full = df[df["split"] == "train"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    if config.quick_run:
        train_full = train_full.sample(config.quick_train_rows, random_state=config.random_state)
        test_df = test_df.sample(config.quick_test_rows, random_state=config.random_state)
        train_full, test_df = train_full.reset_index(drop=True), test_df.reset_index(drop=True)

    # Validation: 10% of training rows, grouped by registered domain like the train/test split
    sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=config.random_state)
    tr_idx, va_idx = next(sgkf.split(train_full, train_full["label"], groups=train_full["registered_domain"]))
    train_df = train_full.iloc[tr_idx].reset_index(drop=True)
    val_df = train_full.iloc[va_idx].reset_index(drop=True)

    # Numeric features: log1p on long-tailed counts, scale on train only, clip to [-3, 3]
    # (limits the effect of extreme values), then one-hot the 20 most common training TLDs.
    numeric = [c for c in df.columns if c not in NON_FEATURE_COLS]
    log_cols = [c for c in numeric if c not in BINARY + RATIO_OR_ENTROPY]
    top_tlds = train_df["tld"].value_counts().head(20).index.tolist()
    scaler = StandardScaler()

    def feature_matrix(frame: pd.DataFrame, fit: bool = False) -> np.ndarray:
        x = frame[numeric].astype(float).copy()
        x[log_cols] = np.log1p(x[log_cols])
        x = scaler.fit_transform(x) if fit else scaler.transform(x)
        x = np.clip(x, -3, 3)
        tld = frame["tld"].where(frame["tld"].isin(top_tlds), "other")
        onehot = pd.get_dummies(pd.Categorical(tld, categories=top_tlds + ["other"]), dtype=float).values
        return np.hstack([x, onehot]).astype(np.float32)

    def make_split(frame: pd.DataFrame, fit: bool = False) -> Split:
        F = feature_matrix(frame, fit=fit)
        X, L = encode_urls(frame["url_norm"], config.max_len)
        return Split(X=X, L=L, F=F, y=frame["label"].values.astype(np.float32), urls=frame["url_norm"])

    train = make_split(train_df, fit=True)
    val = make_split(val_df)
    test = make_split(test_df)

    vectorizer = None
    if tfidf:
        start = time.time()
        vectorizer = TfidfVectorizer(
            analyzer="char",
            ngram_range=(3, 5),
            min_df=5,
            max_features=200_000,
            sublinear_tf=True,
            lowercase=False,  # case in the path can be a signal
            dtype=np.float32,
        )
        train.T = vectorizer.fit_transform(train_df["url_norm"]).tocsr()
        val.T = vectorizer.transform(val_df["url_norm"]).tocsr()
        test.T = vectorizer.transform(test_df["url_norm"]).tocsr()
        if verbose:
            print(f"TF-IDF: {train.T.shape[1]:,} char n-grams, fit on train ({time.time() - start:.0f}s)")

    meta = {
        "numeric_features": numeric,
        "log_cols": log_cols,
        "top_tlds": top_tlds,
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "max_len": config.max_len,
        "pos_weight": float((train.y == 0).sum() / (train.y == 1).sum()),
    }

    if verbose:
        for name, s in [("train", train), ("val", val), ("test", test)]:
            print(f"{name:5s} {len(s):7d} rows | phishing {s.y.mean():.3f}")
        print(f"features: {train.F.shape[1]} | truncated URLs: {(train_df['url_norm'].str.len() > config.max_len).mean():.4f}")

    return Data(
        train=train, val=val, test=test, n_features=train.F.shape[1], meta=meta,
        n_tfidf=train.T.shape[1] if tfidf else 0, tfidf_vectorizer=vectorizer,
    )


# ---------------------------------------------------------------------------
# Batching and prediction
# ---------------------------------------------------------------------------

def make_batches(lengths: np.ndarray, batch_size: int, shuffle: bool, rng=None) -> list[np.ndarray]:
    """Length-bucketed batches: URLs of similar length together, trimmed to the batch's longest URL."""
    if not shuffle:
        order = np.argsort(lengths, kind="stable")
        return [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
    idx = rng.permutation(len(lengths))
    chunk = batch_size * 50  # sort by length inside large random chunks
    batches = []
    for start in range(0, len(idx), chunk):
        part = idx[start : start + chunk]
        part = part[np.argsort(lengths[part], kind="stable")]
        batches += [part[i : i + batch_size] for i in range(0, len(part), batch_size)]
    rng.shuffle(batches)
    return batches


def tfidf_batch(T: sparse.csr_matrix, b: np.ndarray, device: str):
    """Sparse TF-IDF rows -> (column ids, row offsets, values) for nn.EmbeddingBag."""
    rows = T[b]
    ids = torch.from_numpy(rows.indices.astype(np.int64)).to(device)
    offsets = torch.from_numpy(rows.indptr[:-1].astype(np.int64)).to(device)
    values = torch.from_numpy(rows.data.astype(np.float32)).to(device)
    return ids, offsets, values


def to_tensors(b: np.ndarray, split: Split, device: str):
    max_len = int(split.L[b].max())
    xb = torch.from_numpy(split.X[b, :max_len].astype(np.int64)).to(device)
    lb = torch.from_numpy(split.L[b]).to(device)
    fb = torch.from_numpy(split.F[b]).to(device)
    yb = torch.from_numpy(split.y[b]).to(device)
    extra = {}  # optional inputs, passed only to models that declare them
    if split.T is not None:
        extra["tfidf"] = tfidf_batch(split.T, b, device)
    return xb, lb, fb, yb, extra


# model attribute -> (keyword argument, how to prepare it)
OPTIONAL_INPUTS = {
    "uses_tfidf": ("tfidf", "prepare_data(config, tfidf=True)"),
}


def forward(model: nn.Module, xb, lb, fb, extra: dict) -> torch.Tensor:
    """Call the model with the optional inputs it declares (e.g. uses_tfidf = True)."""
    kwargs = {}
    for flag, (key, how) in OPTIONAL_INPUTS.items():
        if getattr(model, flag, False):
            if key not in extra:
                raise ValueError(f"{type(model).__name__} needs '{key}' inputs: use {how}")
            kwargs[key] = extra[key]
    return model(xb, lb, fb, **kwargs)


@torch.no_grad()
def predict_logits(model: nn.Module, split: Split, device: str, batch_size: int = 2048) -> np.ndarray:
    """Raw model outputs (logits) for every row of a split."""
    model.eval()
    logits = np.zeros(len(split), dtype=np.float32)
    for b in make_batches(split.L, batch_size, shuffle=False):
        xb, lb, fb, _, tb = to_tensors(b, split, device)
        logits[b] = forward(model, xb, lb, fb, tb).float().cpu().numpy()
    return logits


def predict(model: nn.Module, split: Split, device: str, batch_size: int = 2048) -> np.ndarray:
    """Phishing probabilities for every row of a split."""
    return 1 / (1 + np.exp(-predict_logits(model, split, device, batch_size)))


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def run_dir(config: Config, run_name: str) -> Path:
    d = Path(config.runs_dir) / run_name
    d.mkdir(parents=True, exist_ok=True)
    return d


def train_model(
    model: nn.Module, data: Data, config: Config, run_name: str, device: str
) -> tuple[nn.Module, pd.DataFrame]:
    """Train with early stopping on validation PR-AUC. Returns the model with its best weights and the history.

    Validation PR-AUC (average precision) is used only to pick the best epoch and drive the
    learning-rate schedule, not as a reported metric: it averages precision over every
    threshold, so it changes smoothly from epoch to epoch. Best-threshold F1 depends on a
    single threshold and jumps around, which ended runs early (DeepFM: stopping on F1 kept
    epoch 5, test F1 0.715; stopping on PR-AUC kept epoch 14, test F1 0.724). Validation F1
    is still logged each epoch.

    - Loss: BCEWithLogitsLoss with pos_weight = benign/phishing ratio (~5x cost for missed phishing),
      with label smoothing on the training targets (config.label_smoothing)
    - AdamW; learning rate halved after `lr_patience` epochs without a validation PR-AUC improvement
    - Gradient clipping at 1.0
    - Accuracy during training uses a 0.5 threshold; train accuracy is measured on the
      batches as they are trained (dropout on), so it slightly understates the real value.

    Display while training (plain text):
    - a progress line during each epoch (batches done, running training loss and accuracy),
      overwritten in place
    - one log line per epoch (epoch, train loss/acc, val loss/acc/F1, learning rate, time),
      also appended to models/<run name>/train_log.txt
    - in a notebook, a table of all epochs so far that updates after every epoch
    """
    log_path = run_dir(config, run_name) / "train_log.txt"
    log_path.write_text("")

    def log(msg: str) -> None:
        print("\r" + msg.ljust(100), flush=True)  # \r + padding overwrites the progress line
        with open(log_path, "a") as f:
            f.write(msg + "\n")

    opt = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="max", factor=config.lr_factor, patience=config.lr_patience
    )
    pos_weight = torch.tensor(data.meta["pos_weight"], device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    rng = np.random.default_rng(config.random_state)
    table = _display_table()

    log(f"[{run_name}] training on {len(data.train):,} URLs, validating on {len(data.val):,} "
        f"(max {config.epochs} epochs, early stopping patience {config.patience})")

    best_ap, best_state, bad_epochs, history = -1.0, None, 0, []
    for epoch in range(1, config.epochs + 1):
        model.train()
        start, total, correct, n = time.time(), 0.0, 0, 0
        batches = make_batches(data.train.L, config.batch_size, shuffle=True, rng=rng)
        for i, b in enumerate(batches, start=1):
            xb, lb, fb, yb, tb = to_tensors(b, data.train, device)
            logits = forward(model, xb, lb, fb, tb)
            # label smoothing on the training targets only; validation loss uses the true 0/1 labels
            targets = yb * (1 - config.label_smoothing) + 0.5 * config.label_smoothing
            loss = loss_fn(logits, targets)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(b)
            correct += ((logits.detach() > 0).float() == yb).sum().item()  # logit > 0  <=>  p > 0.5
            n += len(b)
            if i % 20 == 0 or i == len(batches):
                print(f"\r  epoch {epoch}/{config.epochs}  batch {i}/{len(batches)} "
                      f"({100 * i / len(batches):3.0f}%)  loss {total / n:.4f}  acc {correct / n:.4f}  "
                      f"{time.time() - start:.0f}s", end="", flush=True)

        train_loss, train_acc = total / n, correct / n
        val_logits = predict_logits(model, data.val, device)
        val_loss = F.binary_cross_entropy_with_logits(
            torch.from_numpy(val_logits), torch.from_numpy(data.val.y), pos_weight=pos_weight.cpu()
        ).item()
        val_p = 1 / (1 + np.exp(-val_logits))
        val_ap = float(average_precision_score(data.val.y, val_p))  # early-stopping metric
        val_f1, _ = best_f1(data.val.y, val_p)  # F1 at the best threshold, as used for the test evaluation
        val_acc = float(((val_p >= 0.5) == data.val.y).mean())
        lr = opt.param_groups[0]["lr"]  # learning rate used for this epoch
        sched.step(val_ap)
        improved = val_ap > best_ap
        history.append({
            "epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
            "val_loss": val_loss, "val_acc": val_acc, "val_f1": val_f1, "val_pr_auc": val_ap,
            "lr": lr, "seconds": time.time() - start,
        })
        log(f"[{run_name}] epoch {epoch:2d}/{config.epochs}  "
            f"train loss {train_loss:.4f}  train acc {train_acc:.4f}  |  "
            f"val loss {val_loss:.4f}  val acc {val_acc:.4f}  val F1 {val_f1:.4f}  val PR-AUC {val_ap:.4f}"
            f"{' *' if improved else '  '}  |  lr {lr:.0e}  {time.time() - start:.0f}s")
        if table is not None:
            table.update(_history_table(history))

        if improved:
            best_ap, bad_epochs = val_ap, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= config.patience:
                log(f"[{run_name}] early stopping: no improvement for {config.patience} epochs")
                break

    best = max(history, key=lambda h: h["val_pr_auc"])
    log(f"[{run_name}] done. Best epoch {best['epoch']}: val PR-AUC {best['val_pr_auc']:.4f}, val F1 {best['val_f1']:.4f}, "
        f"val acc {best['val_acc']:.4f} (weights from this epoch are kept). * = new best")
    model.load_state_dict(best_state)
    return model, pd.DataFrame(history)


def _history_table(history: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(history).set_index("epoch")
    df["best"] = np.where(df["val_pr_auc"] == df["val_pr_auc"].max(), "*", "")
    df["seconds"] = df["seconds"].round(0).astype(int)
    return df.round(4)


def _display_table():
    """A display handle that can be updated in place, when running inside a notebook; else None."""
    try:
        from IPython import get_ipython
        from IPython.display import display

        if get_ipython() is None or "IPKernelApp" not in get_ipython().config:
            return None
        return display(pd.DataFrame(), display_id=True)
    except ImportError:
        return None


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def best_f1(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """Highest phishing F1 over all decision thresholds, and the threshold that gives it."""
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    i = int(np.argmax(f1[:-1]))
    return float(f1[i]), float(thr[i])


def best_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """Threshold that maximises phishing F1."""
    return best_f1(y, p)[1]


def monitor_column(history: pd.DataFrame) -> str:
    """Validation column used to pick the best epoch: PR-AUC, or F1 for runs that stopped on F1."""
    return "val_pr_auc" if "val_pr_auc" in history else "val_f1"


def evaluate(model: nn.Module, data: Data, device: str) -> tuple[dict, np.ndarray]:
    """Tune the threshold on validation, then score the untouched test set. Returns (metrics, test probabilities)."""
    p = predict(model, data.test, device)
    return metrics_from_predictions(data.val.y, predict(model, data.val, device), data.test.y, p), p


def metrics_from_predictions(y_val: np.ndarray, p_val: np.ndarray, y: np.ndarray, p: np.ndarray) -> dict:
    """Threshold tuned on validation (max F1), then test precision / recall / F1 / accuracy at that threshold."""
    thr = best_threshold(y_val, p_val)
    pred = (p >= thr).astype(int)
    metrics = {
        "precision": float(precision_score(y, pred)),
        "recall": float(recall_score(y, pred)),
        "F1": float(f1_score(y, pred)),
        "accuracy": float((pred == y).mean()),
        "threshold": thr,
    }
    return metrics


def save_run(
    run_name: str,
    model: nn.Module,
    history: pd.DataFrame,
    metrics: dict,
    test_probs: np.ndarray,
    data: Data,
    config: Config,
    description: str = "",
) -> Path:
    """Write everything compare_models.ipynb needs to models/<run name>/."""
    d = run_dir(config, run_name)
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, d / "weights.pt")
    if data.tfidf_vectorizer is not None and getattr(model, "uses_tfidf", False):
        joblib.dump(data.tfidf_vectorizer, d / "tfidf.joblib")  # needed to score new URLs
    history.to_csv(d / "history.csv", index=False)
    np.save(d / "test_probs.npy", test_probs.astype(np.float32))
    np.save(d / "y_test.npy", data.test.y.astype(np.float32))
    results = {
        "run_name": run_name,
        "model_class": type(model).__name__,
        "description": description,
        "n_parameters": sum(p.numel() for p in model.parameters()),
        "n_features": data.n_features,
        "epochs_trained": int(history["epoch"].max()),
        "best_epoch": int(history.loc[history[monitor_column(history)].idxmax(), "epoch"]),
        "metrics": metrics,
        "config": asdict(config),
        "preprocessing": data.meta,
        "n_tfidf": data.n_tfidf if getattr(model, "uses_tfidf", False) else 0,
        "saved_at": datetime.now().isoformat(timespec="seconds"),
    }
    (d / "results.json").write_text(json.dumps(results, indent=2))
    print(f"saved to {d}")
    return d


# ---------------------------------------------------------------------------
# Plots and loading saved runs
# ---------------------------------------------------------------------------

def plot_history(history: pd.DataFrame, title: str = "") -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.6))
    axes[0].plot(history["epoch"], history["train_loss"], marker="o", ls="--", label="train")
    if "val_loss" in history:
        axes[0].plot(history["epoch"], history["val_loss"], marker="o", label="val")
    axes[0].set(title="Loss", xlabel="epoch")
    axes[0].legend()
    axes[1].plot(history["epoch"], history["train_acc"], marker="o", ls="--", label="train")
    axes[1].plot(history["epoch"], history["val_acc"], marker="o", label="val")
    axes[1].set(title="Accuracy (threshold 0.5)", xlabel="epoch")
    axes[1].legend()
    for col, label in [("val_f1", "val F1"), ("val_pr_auc", "val PR-AUC (early stopping)")]:
        if col in history:
            axes[2].plot(history["epoch"], history[col], marker="o", label=label)
    axes[2].set(title="Validation F1 / PR-AUC", xlabel="epoch")
    axes[2].legend()
    if title:
        fig.suptitle(title)
    plt.tight_layout()
    plt.show()


def plot_confusion(ax, y: np.ndarray, p: np.ndarray, threshold: float, title: str = "") -> None:
    cm = confusion_matrix(y, p >= threshold)
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v:,}", ha="center", va="center", color="white" if v > cm.max() / 2 else "black")
    ax.set(title=title, xticks=[0, 1], yticks=[0, 1], xticklabels=["benign", "phishing"],
           yticklabels=["benign", "phishing"], xlabel="predicted", ylabel="actual")


def load_runs(runs_dir: str | Path = RUNS_DIR) -> dict[str, dict]:
    """Load every saved run (any folder in runs_dir with a results.json)."""
    runs = {}
    for res_path in sorted(Path(runs_dir).glob("*/results.json")):
        d = res_path.parent
        run = json.loads(res_path.read_text())
        run["history"] = pd.read_csv(d / "history.csv")
        run["test_probs"] = np.load(d / "test_probs.npy")
        run["y_test"] = np.load(d / "y_test.npy")
        runs[run["run_name"]] = run
    return runs
