# Phishing Website Detection

Detecting phishing URLs from the URL string alone (no page content), using character-level deep learning (CNN + BiGRU + attention), handcrafted lexical features and TF-IDF character n-grams.

## Results

Test set: 102,021 URLs from **domains never seen during training** (train/test split grouped by registered domain), 17% phishing.

| Model | Input | Test PR-AUC | ROC-AUC | Precision | Recall | F1 | Accuracy | Parameters |
|---|---|---|---|---|---|---|---|---|
| **Wide & Deep: TF-IDF + CNN-BiGRU-attention + MLP** | TF-IDF + URL + features | **0.809** | **0.941** | **0.690** | **0.761** | **0.724** | **0.900** | 388k |
| TF-IDF + logistic regression (baseline) | TF-IDF | 0.775 | 0.932 | | | | | 200k |
| CNN-BiGRU-attention | URL | 0.751 | 0.919 | 0.670 | 0.702 | 0.686 | 0.889 | 184k |
| CNN-BiGRU-attention + MLP | URL + features | 0.746 | 0.922 | 0.656 | 0.734 | 0.693 | 0.888 | 188k |
| CNN-BiGRU-attention + RBF-KAN head | URL + features | 0.745 | 0.914 | 0.636 | 0.742 | 0.685 | 0.883 | 194k |

PR-AUC is the main metric because the classes are imbalanced (random guessing scores 0.17). Precision, recall, F1 and accuracy use a decision threshold tuned on the validation set.

Main findings:
- Combining TF-IDF n-grams with the neural model in a jointly trained **Wide & Deep** model gives the best results, beating both TF-IDF alone and the neural models alone.
- Replacing the MLP head with an **RBF-KAN** head (or a B-spline KAN head, tested separately) gives no gain: the classifier head is not the bottleneck.
- Adding the 29 handcrafted features to the CNN-BiGRU gives no clear gain on its own.

## Dataset

[Malicious URLs dataset](https://www.kaggle.com/datasets/sid321axn/malicious-urls-dataset) (`malicious_phish.csv`, 651,191 URLs labelled `benign`, `defacement`, `phishing` or `malware`). Only `benign` and `phishing` are used. The data is not included in this repository.

## Project structure

```
preprocessing.ipynb          cleaning, URL normalization, feature engineering, domain-grouped split
training/                    one notebook per model; each saves its run to models/<run name>/
  train_cnn_bigru_attn.ipynb
  train_cnn_bigru_attn_mlp.ipynb
  train_cnn_bigru_attn_rbfkan.ipynb
  train_cnn_bigru_attn_mlp_tfidf.ipynb
compare_models.ipynb         loads all saved runs and compares them (no retraining)
src/phishing_website_detection/
  training.py                shared data preparation, training loop, evaluation, saving
  models/
    encoder.py               shared Char-CNN + BiGRU + attention URL encoder
    cnn_bigru.py             URL-only model
    cnn_bigru_mlp.py         URL + numeric features (late fusion, MLP head)
    cnn_bigru_kan.py         URL + numeric features (RBF-KAN head)
    rbf_kan.py               RBF-KAN layer
    cnn_bigru_mlp_tfidf.py   Wide & Deep: TF-IDF linear part + CNN-BiGRU-MLP
```

## Method

**Preprocessing** (`preprocessing.ipynb`)
- Keep `benign` and `phishing`; drop `defacement` and `malware`.
- Normalize URLs: strip `http(s)://` and `www.`, lowercase the hostname. The share of URLs with a scheme differs strongly by class in the raw data (26% of phishing vs 8% of benign), so leaving it in would let models learn a dataset artifact.
- Remove duplicates and URLs that appear with both labels (510,107 URLs remain).
- Engineer 29 lexical features (lengths, character counts, subdomains, IP host, shortener, suspicious keywords, brand outside the registered domain, entropy) and the TLD.
- Split train/test 80/20 **grouped by registered domain**, so no domain appears on both sides.

**Models** share a character-level URL encoder:
```
chars → embedding (64) → Conv1D k=3,5,7 (64 filters each) → MaxPool(2)
      → BiGRU (64 per direction) → additive attention pooling → 128-d
```
Padding is masked throughout (including a length-aware backward GRU), so models cannot learn from URL length via padding.

**Training**: weighted binary cross-entropy for the class imbalance, label smoothing, AdamW (weight decay 1e-2), dropout, learning-rate halving on plateau, and early stopping on validation PR-AUC (validation is also domain-grouped).

## Setup

Requires Python 3.11 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

1. Download `malicious_phish.csv` from Kaggle and place it at `dataset/malicious_phish.csv`.
2. Run `preprocessing.ipynb` (creates `dataset/processed_dataset.csv`).
3. Run any notebook in `training/`. Set `Config(quick_run=True)` in its first cell to train on a 50k-row sample for a quick check.
4. Run `compare_models.ipynb` to compare all trained models.

Training uses the Apple GPU (MPS) or CUDA when available; one full-data epoch takes about 30-60 seconds on an Apple Silicon Mac.
