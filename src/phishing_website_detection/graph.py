"""URL / n-gram graph and full-batch training for the GraphSAGE model.

Graph (bipartite):
- URL nodes: every train, validation and test URL
- n-gram nodes: TF-IDF character 3-5-grams (vocabulary fit on the training URLs only)
- edges: each URL ↔ its top_k n-grams by TF-IDF weight; very common n-grams (in more than
  max_df of training URLs, e.g. "com") are dropped because they connect almost everything

Two URLs that share an n-gram are two hops apart (URL → n-gram → URL), so a 2-hop model
lets each URL learn from structurally similar URLs, even on different domains.

Setup is **transductive**: validation and test URLs are nodes in the graph (their features
flow along edges), but their labels are never used in training. Early stopping, threshold
tuning and test scoring use the same domain-grouped splits as the other models.

Training is full-batch (one gradient step = one pass over the whole graph) on the CPU,
because PyTorch's sparse matrix operations are not implemented for the Apple GPU (MPS).
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import sparse
from torch import nn

from sklearn.metrics import average_precision_score

from .training import Config, Data, best_f1, run_dir


@dataclass
class Graph:
    url_ngram: torch.Tensor   # (n_urls, n_ngrams) CSR, rows sum to 1: mean over a URL's n-grams
    ngram_url: torch.Tensor   # (n_ngrams, n_urls) CSR, rows sum to 1: mean over an n-gram's URLs
    features: torch.Tensor    # (n_urls, n_features) numeric features of every URL node
    y: torch.Tensor           # (n_urls,) labels (only training labels are used for the loss)
    train_idx: torch.Tensor
    val_idx: torch.Tensor
    test_idx: torch.Tensor
    n_ngrams: int
    n_edges: int


def _top_k_per_row(m: sparse.csr_matrix, k: int) -> sparse.csr_matrix:
    """Keep the k largest values in each row of a CSR matrix."""
    m = m.tocsr()
    rows, cols, vals = [], [], []
    for i in range(m.shape[0]):
        start, end = m.indptr[i], m.indptr[i + 1]
        if end == start:
            continue
        v, c = m.data[start:end], m.indices[start:end]
        if len(v) > k:
            keep = np.argpartition(-v, k - 1)[:k]
            v, c = v[keep], c[keep]
        rows.append(np.full(len(v), i)); cols.append(c); vals.append(v)
    return sparse.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=m.shape
    )


def _row_normalize(m: sparse.csr_matrix) -> sparse.csr_matrix:
    sums = np.asarray(m.sum(axis=1)).ravel()
    sums[sums == 0] = 1.0
    return sparse.diags(1.0 / sums) @ m


def _to_torch_csr(m: sparse.csr_matrix) -> torch.Tensor:
    m = m.tocsr().astype(np.float32)
    return torch.sparse_csr_tensor(
        torch.from_numpy(m.indptr.astype(np.int64)), torch.from_numpy(m.indices.astype(np.int64)),
        torch.from_numpy(m.data), size=m.shape,
    )


def build_graph(data: Data, top_k: int = 20, max_df: float = 0.05, verbose: bool = True) -> Graph:
    """Build the URL / n-gram graph from prepare_data(config, tfidf=True) output."""
    if data.train.T is None:
        raise ValueError("build_graph needs TF-IDF features: use prepare_data(config, tfidf=True)")
    start = time.time()
    T = sparse.vstack([data.train.T, data.val.T, data.test.T]).tocsr()

    # drop n-grams that appear in too many training URLs (computed on training rows only)
    doc_freq = np.asarray((data.train.T > 0).mean(axis=0)).ravel()
    keep = np.where((doc_freq > 0) & (doc_freq <= max_df))[0]
    T = T[:, keep]
    T = _top_k_per_row(T, top_k)

    url_ngram = _row_normalize(T)
    ngram_url = _row_normalize(T.T.tocsr())

    n_tr, n_va, n_te = len(data.train), len(data.val), len(data.test)
    idx = np.arange(n_tr + n_va + n_te)
    graph = Graph(
        url_ngram=_to_torch_csr(url_ngram),
        ngram_url=_to_torch_csr(ngram_url),
        features=torch.from_numpy(np.vstack([data.train.F, data.val.F, data.test.F])),
        y=torch.from_numpy(np.concatenate([data.train.y, data.val.y, data.test.y])),
        train_idx=torch.from_numpy(idx[:n_tr]),
        val_idx=torch.from_numpy(idx[n_tr : n_tr + n_va]),
        test_idx=torch.from_numpy(idx[n_tr + n_va :]),
        n_ngrams=len(keep),
        n_edges=T.nnz,
    )
    if verbose:
        n_urls = n_tr + n_va + n_te
        isolated = int((np.diff(T.indptr) == 0).sum())
        print(f"graph: {n_urls:,} URL nodes + {len(keep):,} n-gram nodes "
              f"(dropped {len(doc_freq) - len(keep):,} very common or unused), "
              f"{T.nnz:,} edges | URLs with no edges: {isolated:,} | {time.time() - start:.0f}s")
    return graph


def train_graph_model(
    model: nn.Module,
    graph: Graph,
    config: Config,
    run_name: str,
    steps: int = 200,
    lr: float = 5e-3,
    eval_every: int = 5,
    patience_evals: int = 6,
    lr_patience_evals: int = 4,
) -> tuple[nn.Module, pd.DataFrame]:
    """Full-batch training: each step is one forward/backward pass over the whole graph.

    Same loss and regularization as train_model in training.py (weighted BCE with
    pos_weight, label smoothing, AdamW weight decay, gradient clipping), but the loss only
    uses training URL nodes. Every `eval_every` steps it logs train/val loss, accuracy and
    validation F1 and PR-AUC; training stops after `patience_evals` evaluations without a new
    best validation PR-AUC (the early-stopping metric, as in train_model).

    Learning-rate decay: the rate is multiplied by config.lr_factor (0.5) after
    `lr_patience_evals` evaluations in a row without a new best validation PR-AUC, like the
    other models' schedule. Without it the full-batch steps stay large and the model keeps
    oscillating late in training. 4 evaluations (20 steps) rather than 2: GraphSAGE improves slowly
    and noisily, and halving after 2 cut the rate 5 times in 70 steps and stopped training early
    (50k sample: val PR-AUC 0.703 vs 0.718 with 4).

    Training loss and accuracy are averaged over all steps since the previous evaluation
    (the `eval_every` window), not taken from the last step alone. Each full-batch step sees
    a different random dropout / node-dropout pattern, so single-step values are noisy; the
    average plays the role of the epoch average in train_model.

    The history uses the same columns as train_model ("epoch" = training step), so
    plot_history and compare_models.ipynb work unchanged.
    """
    log_path = run_dir(config, run_name) / "train_log.txt"
    log_path.write_text("")

    def log(msg: str) -> None:
        print(msg, flush=True)
        with open(log_path, "a") as f:
            f.write(msg + "\n")

    y, tr, va = graph.y, graph.train_idx, graph.val_idx
    pos_weight = (y[tr] == 0).sum() / (y[tr] == 1).sum()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=config.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="max", factor=config.lr_factor, patience=lr_patience_evals - 1, min_lr=lr / 64
    )
    log(f"[{run_name}] full-batch training on {len(tr):,} labelled URL nodes, validating on {len(va):,} "
        f"(max {steps} steps, eval every {eval_every}, early stopping patience {patience_evals} evals, "
        f"lr {lr:.0e} halved after {lr_patience_evals} evals without improvement)")

    best_ap, best_state, bad, history = -1.0, None, 0, []
    window_start = time.time()
    window_loss, window_correct, window_n, window_steps = 0.0, 0.0, 0, 0
    for step in range(1, steps + 1):
        model.train()
        logits = model(graph)
        targets = y[tr] * (1 - config.label_smoothing) + 0.5 * config.label_smoothing
        loss = F.binary_cross_entropy_with_logits(logits[tr], targets, pos_weight=pos_weight)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        # accumulate training loss / accuracy over the steps since the last evaluation
        window_loss += loss.item()
        window_correct += float(((logits.detach()[tr] > 0).float() == y[tr]).float().sum())
        window_n += len(tr)
        window_steps += 1
        train_loss, train_acc = window_loss / window_steps, window_correct / window_n

        if step % eval_every and step != steps:
            print(f"\r  step {step}/{steps}  loss {train_loss:.4f}  acc {train_acc:.4f}", end="", flush=True)
            continue
        window_loss, window_correct, window_n, window_steps = 0.0, 0.0, 0, 0

        model.eval()
        with torch.no_grad():
            out = model(graph)
        val_loss = F.binary_cross_entropy_with_logits(out[va], y[va], pos_weight=pos_weight).item()
        val_p = torch.sigmoid(out[va]).numpy()
        val_f1, _ = best_f1(y[va].numpy(), val_p)
        val_ap = float(average_precision_score(y[va].numpy(), val_p))
        val_acc = float(((val_p >= 0.5) == y[va].numpy()).mean())
        current_lr = opt.param_groups[0]["lr"]  # learning rate used for the steps in this window
        sched.step(val_ap)
        improved = val_ap > best_ap
        history.append({
            "epoch": step, "train_loss": train_loss, "train_acc": train_acc,
            "val_loss": val_loss, "val_acc": val_acc, "val_f1": val_f1, "val_pr_auc": val_ap,
            "lr": current_lr, "seconds": time.time() - window_start,
        })
        log(f"[{run_name}] step {step:3d}/{steps}  train loss {train_loss:.4f}  train acc {train_acc:.4f}  |  "
            f"val loss {val_loss:.4f}  val acc {val_acc:.4f}  val F1 {val_f1:.4f}  val PR-AUC {val_ap:.4f}"
            f"{' *' if improved else '  '}  |  lr {current_lr:.0e}  {time.time() - window_start:.0f}s")
        window_start = time.time()
        if improved:
            best_ap, bad = val_ap, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience_evals:
                log(f"[{run_name}] early stopping: no improvement for {patience_evals} evaluations")
                break

    best = max(history, key=lambda h: h["val_pr_auc"])
    log(f"[{run_name}] done. Best step {best['epoch']}: val PR-AUC {best['val_pr_auc']:.4f}, val F1 {best['val_f1']:.4f}, "
        f"val acc {best['val_acc']:.4f} (weights from this step are kept). * = new best")
    model.load_state_dict(best_state)
    return model, pd.DataFrame(history)


@torch.no_grad()
def predict_graph(model: nn.Module, graph: Graph) -> tuple[np.ndarray, np.ndarray]:
    """Phishing probabilities for the validation and test URL nodes."""
    model.eval()
    p = torch.sigmoid(model(graph))
    return p[graph.val_idx].numpy(), p[graph.test_idx].numpy()
