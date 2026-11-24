"""Score new URLs with a trained model from models/<run name>/, and explain the predictions.

    detector = PhishingDetector("models/cnn_bigru_attn_mlp_tfidf")
    detector.predict(["paypal-secure-login.tk/verify", "github.com/python"])
    detector.explain("paypal-secure-login.tk/verify")

The URL goes through exactly the same steps as the training data: normalization and the 29
lexical features (features.py), the saved feature scaling and TLD list, character encoding,
and the saved TF-IDF vectorizer. The decision threshold is the one tuned on validation.

Supported runs: the TF-IDF + CNN-BiGRU-attention + MLP model (cnn_bigru_attn_mlp_tfidf) and
DeepFM + CNN-BiGRU (deepfm_cnn_bigru). GraphSAGE is not supported: it is transductive and can
only score URLs that were nodes of its training graph.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from .features import normalize_url, url_features
from .models import CNNBiGRUMLPTFIDF, DeepFMCNNBiGRU
from .training import encode_urls, make_batches

SUPPORTED = {
    "CNNBiGRUMLPTFIDF": ("TF-IDF + CNN-BiGRU-attention + MLP", CNNBiGRUMLPTFIDF),
    "DeepFMCNNBiGRU": ("DeepFM + CNN-BiGRU-attention", DeepFMCNNBiGRU),
}

# runs saved before the TF-IDF model's parts were renamed use the old parameter names
_OLD_KEYS = [("wide_bias", "tfidf_bias"), ("wide.", "tfidf_linear."), ("deep.", "neural.")]


def _rename_old_keys(state: dict) -> dict:
    renamed = {}
    for k, v in state.items():
        for old, new in _OLD_KEYS:
            if k.startswith(old):
                k = new + k[len(old):]
                break
        renamed[k] = v
    return renamed


@dataclass
class Explanation:
    url: str                       # as entered
    url_norm: str                  # normalized, as the model sees it
    probability: float
    is_phishing: bool
    threshold: float
    char_attention: np.ndarray     # one weight per character of url_norm (attention pooling)
    ngram_contributions: pd.DataFrame  # n-gram, TF-IDF value, weight, contribution to the logit
    features: pd.DataFrame         # the 29 lexical features + TLD, raw values
    logit_parts: dict              # how much each part of the model added to the logit


class PhishingDetector:
    def __init__(self, run_dir: str | Path, device: str = "cpu"):
        run_dir = Path(run_dir)
        self.results = json.loads((run_dir / "results.json").read_text())
        cls_name = self.results["model_class"]
        if cls_name not in SUPPORTED:
            raise ValueError(f"{cls_name} can't score new URLs (supported: {list(SUPPORTED)})")
        self.name, cls = SUPPORTED[cls_name]
        self.run_name = self.results["run_name"]
        self.metrics = self.results["metrics"]
        self.threshold = float(self.metrics["threshold"])
        self.device = device

        meta = self.results["preprocessing"]
        self.numeric = meta["numeric_features"]
        self.log_cols = meta["log_cols"]
        self.top_tlds = meta["top_tlds"]
        self.mean = np.array(meta["scaler_mean"])
        self.scale = np.array(meta["scaler_scale"])
        self.max_len = meta["max_len"]

        # saved test-set predictions, to report metrics at any threshold
        self._y_test = np.load(run_dir / "y_test.npy")
        self._p_test = np.load(run_dir / "test_probs.npy")

        self.vectorizer = joblib.load(run_dir / "tfidf.joblib")
        self.vocab = np.array(self.vectorizer.get_feature_names_out())
        n_tfidf = len(self.vocab)
        self.model = cls(n_features=self.results["n_features"], n_tfidf=n_tfidf)
        state = _rename_old_keys(torch.load(run_dir / "weights.pt", map_location="cpu"))
        self.model.load_state_dict(state)
        self.model.to(device).eval()

    def metrics_at(self, threshold: float) -> dict:
        """Test-set precision / recall / F1 / accuracy and error counts if `threshold` were used."""
        y, pred = self._y_test == 1, self._p_test >= threshold
        tp, fp, fn = int((pred & y).sum()), int((pred & ~y).sum()), int((~pred & y).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        return {
            "precision": precision, "recall": recall,
            "F1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "accuracy": float((pred == y).mean()), "false_alarms": fp, "missed_phishing": fn,
        }

    # ---------------------------------------------------------------- inputs
    def _prepare(self, urls: list[str]):
        norm = [normalize_url(u) for u in urls]
        feats = pd.DataFrame([url_features(u) for u in norm])
        x = feats[self.numeric].astype(float).copy()
        x[self.log_cols] = np.log1p(x[self.log_cols])
        x = np.clip((x.values - self.mean) / self.scale, -3, 3)
        tld = feats["tld"].where(feats["tld"].isin(self.top_tlds), "other")
        onehot = pd.get_dummies(pd.Categorical(tld, categories=self.top_tlds + ["other"]), dtype=float).values
        F = np.hstack([x, onehot]).astype(np.float32)
        X, L = encode_urls(pd.Series(norm), self.max_len)
        T = self.vectorizer.transform(norm).tocsr()
        return norm, feats, F, X, L, T

    def _tensors(self, b, F, X, L, T):
        max_len = int(L[b].max())
        rows = T[b]
        tfidf = (
            torch.from_numpy(rows.indices.astype(np.int64)).to(self.device),
            torch.from_numpy(rows.indptr[:-1].astype(np.int64)).to(self.device),
            torch.from_numpy(rows.data.astype(np.float32)).to(self.device),
        )
        return (
            torch.from_numpy(X[b, :max_len].astype(np.int64)).to(self.device),
            torch.from_numpy(L[b]).to(self.device),
            torch.from_numpy(F[b]).to(self.device),
            tfidf,
        )

    # ---------------------------------------------------------------- predict
    @torch.no_grad()
    def predict(self, urls: list[str], batch_size: int = 1024, threshold: float | None = None) -> pd.DataFrame:
        """One row per URL: normalized URL, phishing probability and the decision.

        threshold: decision threshold; defaults to the one tuned on validation.
        """
        threshold = self.threshold if threshold is None else threshold
        urls = [u for u in urls if str(u).strip()]
        if not urls:
            return pd.DataFrame(columns=["url", "url_norm", "probability", "prediction"])
        norm, _, F, X, L, T = self._prepare(urls)
        probs = np.zeros(len(urls), dtype=np.float32)
        for b in make_batches(L, batch_size, shuffle=False):
            xb, lb, fb, tb = self._tensors(b, F, X, L, T)
            probs[b] = torch.sigmoid(self.model(xb, lb, fb, tfidf=tb)).cpu().numpy()
        return pd.DataFrame({
            "url": urls, "url_norm": norm, "probability": probs,
            "prediction": np.where(probs >= threshold, "phishing", "benign"),
        })

    # ---------------------------------------------------------------- explain
    @torch.no_grad()
    def explain(self, url: str, top_k: int = 10, threshold: float | None = None) -> Explanation:
        """Prediction for one URL plus what drove it (threshold defaults to the tuned one)."""
        threshold = self.threshold if threshold is None else threshold
        norm, feats, F, X, L, T = self._prepare([url])
        b = np.array([0])
        xb, lb, fb, tb = self._tensors(b, F, X, L, T)
        logit = float(self.model(xb, lb, fb, tfidf=tb))
        prob = 1 / (1 + np.exp(-logit))

        # attention pooling weights from the CNN-BiGRU encoder: one weight per pooled
        # position, each covering 2 characters (MaxPool(2) in encoder.py)
        encoder = self.model.neural.encoder if hasattr(self.model, "neural") else self.model.encoder
        _, weights = encoder(xb, lb)
        w = weights[0].cpu().numpy()
        char_attention = np.repeat(w, 2)[: int(L[0])]
        if char_attention.max() > 0:
            char_attention = char_attention / char_attention.max()

        # n-gram contributions of the linear (first-order) part: weight x TF-IDF value
        linear = self.model.tfidf_linear if hasattr(self.model, "tfidf_linear") else self.model.ngram_w
        row = T[0]
        ngram_w = linear.weight[torch.from_numpy(row.indices.astype(np.int64))].squeeze(-1).cpu().numpy()
        contrib = pd.DataFrame({
            "n-gram": self.vocab[row.indices], "tf-idf": row.data, "weight": ngram_w, "contribution": ngram_w * row.data,
        })
        contrib = contrib.reindex(contrib["contribution"].abs().sort_values(ascending=False).index).head(top_k)

        if hasattr(self.model, "tfidf_linear"):
            tfidf_part = float(self.model.tfidf_logit(tb))
            parts = {"TF-IDF linear part": tfidf_part, "neural part (CNN-BiGRU + features)": logit - tfidf_part}
        else:
            ngram_part = float(linear(*tb[:2], per_sample_weights=tb[2]).squeeze())
            parts = {"n-gram weights (1st order)": ngram_part, "features (FM) + neural part": logit - ngram_part}

        feature_table = feats.drop(columns=["registered_domain"]).T.rename(columns={0: "value"})
        return Explanation(
            url=url, url_norm=norm[0], probability=float(prob), is_phishing=bool(prob >= threshold),
            threshold=threshold, char_attention=char_attention, ngram_contributions=contrib.reset_index(drop=True),
            features=feature_table, logit_parts=parts,
        )
