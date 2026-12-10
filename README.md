# Phishing Website Detection

This project detects phishing websites from the URL string alone, without opening the page. It trains three hybrid deep learning models on the Kaggle Malicious URLs dataset and serves the best two in a Streamlit web app that scores URLs and explains each decision.

The best model, **TF-IDF + CNN-BiGRU-attention + MLP**, reaches F1 0.728 (precision 0.706, recall 0.751) on 102,021 test URLs from domains it never saw during training. Full results are [further down](#results).

**Contents:** [Quick start](#quick-start) · [What you need to run the app](#what-you-need-to-run-the-app) · [Using the app](#using-the-app) · [Results](#results) · [Tests](#tests) · [Project structure](#project-structure) · [Dataset](#dataset) · [Method](#method) · [Detailed findings](#detailed-findings)

## Quick start

Requires Python 3.11 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

The data and the trained models are **not in this repository** (both are too large for GitHub), so the app can't start until you've trained at least one model:

1. Download `malicious_phish.csv` from [Kaggle](https://www.kaggle.com/datasets/sid321axn/malicious-urls-dataset) and place it at `dataset/malicious_phish.csv`.
2. Run `preprocessing.ipynb`. It creates `dataset/processed_dataset.csv`.
3. Run `training/train_cnn_bigru_attn_mlp_tfidf.ipynb` (and, if you want the second model in the app, `training/train_deepfm_cnn_bigru.ipynb`). Each notebook saves its trained run to `models/<run name>/`.
4. Launch the app:

```bash
uv run streamlit run app/app.py
```

Training uses the Apple GPU (MPS) or CUDA when available; one full-data epoch takes about 30-60 seconds on an Apple Silicon Mac. For a quick check, set `Config(quick_run=True)` in a training notebook's first cell to train on a 50k-row sample (the metrics will be lower than the full run's).

## What you need to run the app

The app loads trained runs from `models/`. It looks for these two folders and offers whichever ones exist:

| Folder | Created by | Shown in the app as |
|---|---|---|
| `models/cnn_bigru_attn_mlp_tfidf/` | `training/train_cnn_bigru_attn_mlp_tfidf.ipynb` | TF-IDF + CNN-BiGRU-attention + MLP (default) |
| `models/deepfm_cnn_bigru/` | `training/train_deepfm_cnn_bigru.ipynb` | DeepFM + CNN-BiGRU-attention |

Each run folder must contain the files the training notebook writes:

- `weights.pt`: the trained model weights
- `results.json`: model class, tuned threshold, metrics, and the preprocessing parameters (feature list, scaler, TLD list, maximum URL length)
- `tfidf.joblib`: the fitted TF-IDF vectorizer
- `test_probs.npy` and `y_test.npy`: test-set predictions and labels, used for the performance numbers in the sidebar

If neither folder has a `weights.pt`, the app stops with "No trained model found in `models/`".

`dataset/processed_dataset.csv` is optional for the app. Without it, the "Try examples from the test set" panel is hidden, but you can still type or upload URLs.

## Using the app

A single-page Streamlit app scores new URLs with the trained models and explains each prediction. It analyzes only the URL text and never opens the website.

- **Check one or many URLs:** type them one per line, upload a CSV with a `url` column, or try **random examples from the test set** (4 phishing + 4 benign, redrawn with one click). Test-set URLs come from domains the models never saw in training, and their actual dataset labels are shown next to the predictions with a correct/wrong count. Results show the verdict, phishing probability and the **name of the model used**, and can be downloaded as CSV.
- **Explanation of a chosen URL:** the CNN-BiGRU's attention over the URL's characters, the character n-grams that pushed the score toward phishing or benign, a breakdown of the score by model part, and the URL's lexical features.
- **Decision threshold:** fixed at **50%**: a URL is flagged as phishing when its probability is at least 0.5. That's lower than each model's best-F1 threshold from validation (63-67%), trading some false alarms for catching more phishing: for TF-IDF + CNN-BiGRU-attention + MLP on the test set, recall 0.844 and precision 0.607 at 50%, vs recall 0.751 and precision 0.706 at its best-F1 threshold. The sidebar shows test precision, recall, F1, accuracy, false alarms and missed phishing at this threshold.
- **Model selector (sidebar):** TF-IDF + CNN-BiGRU-attention + MLP (default) or DeepFM + CNN-BiGRU-attention. GraphSAGE is not offered: it is transductive and can only score URLs that were part of its training graph.

New URLs go through exactly the same preprocessing as the training data (`features.py`, `inference.py`); on 2,000 test URLs the app's predictions match the saved test predictions to within 1e-6. The tests in `tests/` check this automatically.

## Results

Test set: 102,021 URLs from **domains never seen during training** (train/test split grouped by registered domain), 17% phishing.

| Model | Input | Precision | Recall | **F1** | Accuracy | Parameters |
|---|---|---|---|---|---|---|
| **TF-IDF + CNN-BiGRU-attention + MLP** | TF-IDF + URL + features | 0.706 | **0.751** | **0.728** | **0.904** | 388k |
| **DeepFM + CNN-BiGRU-attention** (FM on numeric features) | TF-IDF + URL + features | **0.709** | 0.745 | **0.726** | **0.904** | 545k |
| GraphSAGE on a URL / n-gram graph | TF-IDF n-gram graph + features | 0.609 | 0.695 | 0.649 | 0.871 | 58k |

F1 on the phishing class is the main metric: with 83% benign URLs, accuracy is high even for weak models (always answering "benign" scores 0.83). All metrics use a decision threshold tuned on the validation set (the one maximizing F1), then applied unchanged to the test set.

The CNN-BiGRU + TF-IDF model and DeepFM are effectively tied: a 0.001 F1 gap, smaller than the run-to-run variation between training runs (about ±0.01). They also make different mistakes: of roughly 9,850 test errors each, they share about 6,900, so an ensemble of the two is a natural next step. 4,554 test URLs are misclassified by all three models.

`compare_models.ipynb` reproduces this table from the saved runs, with training curves, precision-recall curves, confusion matrices and the error overlap. To see the results of all saved runs, run it after training.

## Tests

```bash
uv run pytest
```

- `tests/test_features.py` checks URL normalization and the lexical features on hand-written URLs, and (when `dataset/processed_dataset.csv` exists) that `features.py` still reproduces the normalized URLs and features stored by `preprocessing.ipynb`.
- `tests/test_inference.py` checks prediction behavior: that the app's code path reproduces each saved run's test predictions, that different spellings of the same URL get the same score, and that the verdicts follow the threshold. These tests are skipped for runs that haven't been trained.

## Project structure

```
preprocessing.ipynb          cleaning, URL normalization, feature engineering, domain-grouped split
training/
  train_cnn_bigru_attn_mlp_tfidf.ipynb   trains the TF-IDF + CNN-BiGRU-attention + MLP model; saves to models/<run name>/
  train_deepfm_cnn_bigru.ipynb           trains DeepFM with the CNN-BiGRU-attention encoder
  train_graphsage.ipynb                  trains GraphSAGE on a URL / n-gram graph
compare_models.ipynb         loads all saved runs and compares them (no retraining)
app/app.py                   Streamlit web app: score and explain new URLs
tests/                       tests for URL normalization, features and prediction
src/phishing_website_detection/
  training.py                data preparation, training loop, evaluation, saving
  graph.py                   URL / n-gram graph construction and full-batch GraphSAGE training
  features.py                URL normalization and the 29 lexical features (same code as preprocessing.ipynb)
  inference.py               load a trained run and score / explain new URLs (used by the app)
  models/
    deepfm_cnn_bigru.py      DeepFM: n-gram weights + FM on numeric features + CNN-BiGRU-attention + MLP
    graphsage.py             GraphSAGE: 2-hop message passing URL → n-gram → URL
    cnn_bigru_mlp_tfidf.py   TF-IDF + CNN-BiGRU-attention + MLP: TF-IDF linear part + CNN-BiGRU-MLP neural part
    cnn_bigru_mlp.py         neural part: URL encoder + numeric-feature branch, MLP head
    encoder.py               Char-CNN + BiGRU + attention URL encoder
```

To add a new model, add its architecture under `src/phishing_website_detection/models/`, export it in `models/__init__.py`, and copy the training notebook with a new `RUN_NAME` and `MODEL_CLASS`.

## Dataset

[Malicious URLs dataset](https://www.kaggle.com/datasets/sid321axn/malicious-urls-dataset) (`malicious_phish.csv`, 651,191 URLs labelled `benign`, `defacement`, `phishing` or `malware`). Only `benign` and `phishing` are used. The data is not included in this repository.

## Method

**Preprocessing** (`preprocessing.ipynb`)
- Keep `benign` and `phishing`; drop `defacement` and `malware`.
- Normalize URLs: strip `http(s)://` and `www.`, lowercase the hostname. The share of URLs with a scheme differs strongly by class in the raw data (26% of phishing vs 8% of benign), so leaving it in would let models learn a dataset artifact.
- Remove duplicates and URLs that appear with both labels (510,107 URLs remain).
- Engineer 29 lexical features (lengths, character counts, subdomains, IP host, shortener, suspicious keywords, brand outside the registered domain, entropy) and the TLD.
- Split train/test 80/20 **grouped by registered domain**, so no domain appears on both sides.

**Model** (TF-IDF + CNN-BiGRU-attention + MLP): two parts trained jointly on one loss, with their logits summed (following Cheng et al., 2016).
```
TF-IDF char 3-5-grams (sparse, ~200k) → linear layer (TF-IDF linear part) ─┐
                                                                            ├→ linear logit + neural logit → sigmoid
URL + numeric features → CNN-BiGRU-attention + MLP (neural part) ───────────┘
```
- **TF-IDF linear part:** a linear layer over TF-IDF character n-grams, implemented as a sparse `nn.EmbeddingBag`. It memorizes specific patterns such as `.tk/` or `-login`.
- **Neural part:** a character-level URL encoder plus a small MLP on the numeric features:
  ```
  chars → embedding (64) → Conv1D k=3,5,7 (64 filters each) → MaxPool(2)
        → BiGRU (64 per direction) → additive attention pooling → 128-d
  ```
  Padding is masked throughout (including a length-aware backward GRU), so the model cannot learn from URL length via padding.

**Training**: weighted binary cross-entropy for the class imbalance, label smoothing, AdamW (weight decay 1e-2), dropout, learning-rate halving on plateau, and early stopping on validation PR-AUC (validation is also domain-grouped). PR-AUC is used only to choose the epoch, because it changes smoothly between epochs; best-threshold F1 jumps around and ended runs early (DeepFM: test F1 0.715 when stopping on F1 vs 0.724 on PR-AUC).

## Detailed findings

- Combining TF-IDF n-grams with the neural model in one jointly trained model (**TF-IDF + CNN-BiGRU-attention + MLP**) gives the best results.
- **DeepFM:** learned pairwise interactions between the numeric features add nothing measurable over the TF-IDF + CNN-BiGRU-attention + MLP model (same F1). The n-grams get first-order weights only; giving each of the 200k n-grams an embedding would let the model memorize training domains.
- **GraphSAGE** (2-hop URL → n-gram → URL graph, `train_graphsage.ipynb`) is the weakest model (test F1 0.649). With one embedding per n-gram it memorized training URLs (train accuracy 0.98 while validation loss kept rising); hashing n-grams into 4,096 shared embeddings, 30% node dropout and a lower learning rate removed the overfitting (train and validation accuracy both ~0.84, validation loss falling throughout) but not the performance gap. It sees only which n-grams a URL contains, not their order, and passing information between URLs that share n-grams adds little beyond the n-grams themselves on this dataset.
