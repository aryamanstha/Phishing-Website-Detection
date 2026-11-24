"""Phishing URL detector: web app for the trained models.

Run from the project root:
    uv run streamlit run app/app.py

The app only analyzes the URL text; it never opens or downloads the URL.
"""

from __future__ import annotations

import html
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from phishing_website_detection.inference import PhishingDetector
from phishing_website_detection.training import RUNS_DIR

# run folder in models/ -> shown in the model selector (first available one is the default)
RUNS = {
    "cnn_bigru_attn_mlp_tfidf": "TF-IDF + CNN-BiGRU-attention + MLP",
    "deepfm_cnn_bigru": "DeepFM + CNN-BiGRU-attention",
}

# Examples are drawn at random from the test set: URLs from domains the models never saw
# during training, with their actual labels from the dataset.
N_EXAMPLES_PER_CLASS = 4
DATASET = Path(RUNS_DIR).parent / "dataset" / "processed_dataset.csv"

# Default decision threshold. 0.5 favors catching phishing (recall) over avoiding false alarms;
# each model's best-F1 threshold from validation is about 0.63-0.67.
DEFAULT_THRESHOLD = 0.50

st.set_page_config(page_title="Phishing URL Detector", page_icon="🛡️", layout="wide")


@st.cache_resource(show_spinner="Loading model…")
def load_detector(run: str) -> PhishingDetector:
    return PhishingDetector(Path(RUNS_DIR) / run)


@st.cache_data(show_spinner="Loading test-set examples…")
def load_test_urls() -> pd.DataFrame | None:
    """Raw URL and label of every test-set URL (None if the dataset isn't available)."""
    if not DATASET.exists():
        return None
    df = pd.read_csv(DATASET, usecols=["url", "type", "split"], keep_default_na=False, na_values=[])
    test = df[df["split"] == "test"]
    return test.assign(url=test["url"].astype(str).str.strip())[["url", "type"]].drop_duplicates("url").reset_index(drop=True)


available = {run: label for run, label in RUNS.items() if (Path(RUNS_DIR) / run / "weights.pt").exists()}

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Model")
    if not available:
        st.error("No trained model found in `models/`. Run a notebook in `training/` first.")
        st.stop()
    run = st.selectbox("Model", list(available), format_func=available.get, label_visibility="collapsed")
    detector = load_detector(run)

    st.header("Decision threshold")
    threshold = st.slider(
        "Flag a URL as phishing when its probability is at least", 0.05, 0.95, DEFAULT_THRESHOLD, 0.01,
        format="%.2f",
        help="Lower = catches more phishing but raises more false alarms. "
             f"The value that maximized F1 on validation for this model is {detector.threshold:.2f}.",
    )
    st.caption(f"Default {DEFAULT_THRESHOLD:.0%}. Best-F1 threshold for this model: {detector.threshold:.0%}.")

    m = detector.metrics_at(threshold)
    st.caption(f"Test-set performance at this threshold (102,021 URLs from unseen domains)")
    c1, c2 = st.columns(2)
    c1.metric("F1", f"{m['F1']:.3f}")
    c2.metric("Accuracy", f"{m['accuracy']:.3f}")
    c1.metric("Precision", f"{m['precision']:.3f}")
    c2.metric("Recall", f"{m['recall']:.3f}")
    c1.metric("False alarms", f"{m['false_alarms']:,}")
    c2.metric("Missed phishing", f"{m['missed_phishing']:,}")
    st.divider()
    st.caption(
        "The app analyzes only the URL text and never visits the website. "
        "It's a research model: treat its output as a signal, not a guarantee."
    )

# ---------------------------------------------------------------- session state
st.session_state.setdefault("urls_text", "")
st.session_state.setdefault("checked", [])  # URLs from the last check
st.session_state.setdefault("example_seed", 0)
test_urls = load_test_urls()
known_labels = st.session_state.setdefault("known_labels", {})  # actual labels of examples shown so far


def draw_examples(seed: int) -> pd.DataFrame:
    """A random set of test-set URLs: N_EXAMPLES_PER_CLASS phishing and as many benign, shuffled."""
    parts = [test_urls[test_urls["type"] == t].sample(N_EXAMPLES_PER_CLASS, random_state=seed)
             for t in ("phishing", "benign")]
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


def new_examples() -> None:
    st.session_state.example_seed += 1


def set_urls(urls: list[str]) -> None:
    """Fill the input box and check these URLs right away."""
    st.session_state.urls_text = "\n".join(urls)
    st.session_state.checked = urls


# ---------------------------------------------------------------- header + examples
st.title("🛡️ Phishing URL Detector")
st.write(
    "Enter one URL or many (one per line) to check whether they look like phishing links. "
    "Pick a result to see which parts of the URL drove the decision."
)

with st.expander("Try examples from the test set", expanded=not st.session_state.checked):
    if test_urls is None:
        st.info("Examples need `dataset/processed_dataset.csv` (created by `preprocessing.ipynb`).")
    else:
        examples = draw_examples(st.session_state.example_seed)
        known_labels.update(dict(zip(examples["url"], examples["type"])))
        st.caption(
            f"{2 * N_EXAMPLES_PER_CLASS} random URLs from the test set: their domains never appeared in training, "
            "so they're new to the model. Click one to check it, or check them all; "
            "the results show each URL's actual label from the dataset."
        )
        b1, b2 = st.columns(2)
        b1.button(f"Check all {len(examples)}", on_click=set_urls, args=(examples["url"].tolist(),),
                  use_container_width=True, type="primary")
        b2.button("🎲 New random examples", on_click=new_examples, use_container_width=True)
        cols = st.columns(2)
        for i, ex in examples.iterrows():
            label = ex["url"] if len(ex["url"]) <= 80 else ex["url"][:77] + "…"
            cols[i % 2].button(label, key=f"ex{st.session_state.example_seed}_{i}",
                               on_click=set_urls, args=([ex["url"]],), use_container_width=True)

# ---------------------------------------------------------------- input
with st.form("check"):
    st.text_area("URLs", key="urls_text", height=140, placeholder="one URL per line, e.g. secure-login.example-bank.com/verify")
    upload = st.file_uploader("…or upload a CSV file with a `url` column", type="csv")
    submitted = st.form_submit_button("Check URLs", type="primary")

if submitted:
    urls = [u.strip() for u in st.session_state.urls_text.splitlines() if u.strip()]
    if upload is not None:
        uploaded = pd.read_csv(upload)
        if "url" in uploaded.columns:
            urls += uploaded["url"].dropna().astype(str).str.strip().tolist()
        else:
            st.error("The CSV needs a column named `url`.")
    st.session_state.checked = urls

urls = st.session_state.checked
if not urls:
    st.stop()


def attention_html(text: str, weights) -> str:
    """URL characters with a red background whose strength is the attention weight."""
    spans = [
        f'<span style="background: rgba(220, 38, 38, {0.08 + 0.72 * float(w):.2f}); '
        f'padding: 2px 0; border-radius: 2px">{html.escape(ch)}</span>'
        for ch, w in zip(text, weights)
    ]
    return (
        '<div style="font-family: ui-monospace, monospace; font-size: 1.15rem; line-height: 2.2; '
        'word-break: break-all; color: inherit">' + "".join(spans) + "</div>"
    )


# ---------------------------------------------------------------- results table
with st.spinner(f"Checking {len(urls):,} URL{'s' if len(urls) != 1 else ''}…"):
    results = detector.predict(urls, threshold=threshold)
n_phish = int((results["prediction"] == "phishing").sum())
# actual dataset labels, for example URLs from the test set
results["actual"] = results["url"].map(known_labels).fillna("")
labelled = results["actual"] != ""

st.subheader("Results")
st.markdown(f"Checked with **{detector.name}** · decision threshold {threshold:.0%}")
if len(results) > 1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("URLs checked", f"{len(results):,}")
    c2.metric("Flagged as phishing", f"{n_phish:,}")
    c3.metric("Benign", f"{len(results) - n_phish:,}")
    if labelled.any():
        correct = int((results.loc[labelled, "prediction"] == results.loc[labelled, "actual"]).sum())
        c4.metric("Correct (vs dataset label)", f"{correct} of {int(labelled.sum())}")
    columns = ["prediction", "actual", "probability", "url", "url_norm"] if labelled.any() else \
        ["prediction", "probability", "url", "url_norm"]
    table = results[columns].sort_values("probability", ascending=False)
    MAX_SHOWN = 1_000  # large uploads: show the highest-scoring URLs; the CSV download has all of them
    if len(table) > MAX_SHOWN:
        st.caption(f"Showing the {MAX_SHOWN:,} URLs with the highest phishing probability out of {len(table):,}. "
                   "Download the CSV for all results.")
        table = table.head(MAX_SHOWN)
    colored = ["prediction", "actual"] if labelled.any() else ["prediction"]
    st.dataframe(
        table.style.format({"probability": "{:.1%}"})
        .map(lambda v: "color: #dc2626; font-weight: 600" if v == "phishing" else "color: #16a34a", subset=colored),
        hide_index=True, use_container_width=True, height=min(38 + 35 * len(table), 420),
    )
    st.download_button(
        "Download results as CSV", results.assign(model=detector.name, threshold=threshold).to_csv(index=False).encode(),
        "phishing_predictions.csv", "text/csv",
    )
    selected = st.selectbox(
        "Explain a URL", table["url"].tolist(),
        format_func=lambda u: f"{u}   ({results.loc[results['url'] == u, 'probability'].iloc[0]:.1%})",
    )
else:
    selected = results["url"].iloc[0]

# ---------------------------------------------------------------- explanation
e = detector.explain(selected, threshold=threshold)
verdict = "Phishing" if e.is_phishing else "Benign"
color = "#dc2626" if e.is_phishing else "#16a34a"
st.markdown(
    f'<div style="padding: 1rem 1.25rem; border-radius: 0.6rem; border: 2px solid {color}; margin: 0.75rem 0 0.5rem">'
    f'<div style="font-family: ui-monospace, monospace; word-break: break-all; margin-bottom: 0.4rem">{html.escape(e.url)}</div>'
    f'<span style="font-size: 1.6rem; font-weight: 700; color: {color}">{verdict}</span>'
    f'<span style="font-size: 1.05rem; margin-left: 1rem">phishing probability <b>{e.probability:.1%}</b> '
    f'(threshold {e.threshold:.1%})</span>'
    f'<div style="font-size: 0.9rem; opacity: 0.75; margin-top: 0.3rem">Model: {html.escape(detector.name)}</div>'
    + (
        f'<div style="font-size: 0.95rem; margin-top: 0.3rem">Actual label in the dataset: <b>{known_labels[e.url]}</b> '
        f'{"✅ correct" if (known_labels[e.url] == "phishing") == e.is_phishing else "❌ wrong"}</div>'
        if e.url in known_labels else ""
    )
    + "</div>",
    unsafe_allow_html=True,
)
st.progress(min(max(e.probability, 0.0), 1.0))
st.caption(f"Normalized URL the model sees: `{e.url_norm}`")

left, right = st.columns([3, 2])
with left:
    st.subheader("Where the model looked")
    st.caption("Attention weights of the CNN-BiGRU encoder: darker red = more influence on its summary of the URL.")
    st.markdown(attention_html(e.url_norm, e.char_attention), unsafe_allow_html=True)

    st.subheader("N-grams that pushed the decision")
    st.caption("Linear weight × TF-IDF value. Positive pushes toward phishing, negative toward benign.")
    chart_df = e.ngram_contributions.assign(
        direction=lambda d: d["contribution"].map(lambda v: "toward phishing" if v > 0 else "toward benign")
    )
    chart = (
        alt.Chart(chart_df)
        .mark_bar()
        .encode(
            x=alt.X("contribution:Q", title="contribution to the score"),
            y=alt.Y("n-gram:N", sort="-x", title=None, axis=alt.Axis(labelOverlap=False, labelLimit=160)),
            color=alt.Color(
                "direction:N",
                scale=alt.Scale(domain=["toward phishing", "toward benign"], range=["#dc2626", "#16a34a"]),
                legend=alt.Legend(orient="bottom", title=None),
            ),
            tooltip=["n-gram", alt.Tooltip("tf-idf:Q", format=".3f"), alt.Tooltip("weight:Q", format=".3f"),
                     alt.Tooltip("contribution:Q", format=".3f")],
        )
        .properties(height=alt.Step(26))
    )
    st.altair_chart(chart, use_container_width=True)

with right:
    st.subheader("Score breakdown")
    st.caption("How much each part of the model added to the score (logit; above 0 leans phishing).")
    for part, value in e.logit_parts.items():
        st.metric(part, f"{value:+.3f}")
    st.metric("total score (logit)", f"{sum(e.logit_parts.values()):+.3f}")

    st.subheader("URL features")
    notable = ["brand_in_subdomain_or_path", "n_suspicious_words", "is_ip", "is_shortener",
               "n_subdomains", "n_hyphens", "host_entropy", "tld", "url_len"]
    feats = e.features["value"].map(lambda v: f"{v:.3f}".rstrip("0").rstrip(".") if isinstance(v, float) else str(v))
    feats = feats.rename_axis("feature").to_frame()
    st.dataframe(feats.loc[notable], use_container_width=True)
    with st.expander("All 29 features"):
        st.dataframe(feats, use_container_width=True, height=420)
