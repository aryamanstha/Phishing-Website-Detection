"""Prediction behavior of the trained runs the web app uses (inference.PhishingDetector).

Each test runs once per run in APP_RUNS and is skipped if that run hasn't been trained.
"""

import numpy as np
import pytest

from conftest import APP_RUNS, MODELS_DIR
from phishing_website_detection.inference import PhishingDetector

N_TEST_URLS = 2000  # how many saved test predictions to reproduce

EXAMPLE_URLS = [
    "paypal.com-secure-login.verify-account.tk/signin/update",
    "en.wikipedia.org/wiki/Phishing",
    "amazon.com/gp/css/order-history",
    "bit.ly/3xYz",
    "192.168.0.1/login.php",
]


@pytest.fixture(scope="module", params=APP_RUNS)
def detector(request) -> PhishingDetector:
    run_dir = MODELS_DIR / request.param
    if not (run_dir / "weights.pt").exists():
        pytest.skip(f"models/{request.param} not trained")
    return PhishingDetector(run_dir)


def test_reproduces_saved_test_predictions(detector, processed_dataset):
    """Raw test URLs through the app's code path give the probabilities saved at training time.

    This covers the whole path: normalization, features, scaling, TF-IDF and the model.
    """
    if detector.results["config"]["quick_run"]:
        pytest.skip("quick_run model: its saved test predictions are on a random sample")
    test = processed_dataset[processed_dataset["split"] == "test"].reset_index(drop=True)
    assert len(test) == len(detector._p_test), "saved predictions don't match the current test split"

    head = test.head(N_TEST_URLS)
    out = detector.predict(head["url"].tolist())
    assert len(out) == len(head)
    np.testing.assert_array_equal(head["label"].to_numpy(), detector._y_test[:N_TEST_URLS])
    np.testing.assert_allclose(out["probability"].to_numpy(), detector._p_test[:N_TEST_URLS], atol=1e-5)


def test_spellings_of_one_url_get_the_same_score(detector):
    spellings = [
        "https://www.PayPal.com.secure-login.tk/Verify/",
        "http://paypal.com.secure-login.tk/Verify",
        "paypal.com.secure-login.tk/Verify",
    ]
    out = detector.predict(spellings)
    assert out["url_norm"].nunique() == 1
    assert np.ptp(out["probability"].to_numpy()) < 1e-6


def test_score_does_not_depend_on_the_batch(detector):
    """A URL scored alone gets the same probability as in a batch of URLs of other lengths."""
    together = detector.predict(EXAMPLE_URLS)["probability"].to_numpy()
    alone = np.array([detector.predict([u])["probability"].iloc[0] for u in EXAMPLE_URLS])
    np.testing.assert_allclose(together, alone, atol=1e-5)


@pytest.mark.parametrize("threshold", [0.5, None, 0.0, 1.01])
def test_verdict_follows_threshold(detector, threshold):
    out = detector.predict(EXAMPLE_URLS, threshold=threshold)
    t = detector.threshold if threshold is None else threshold
    expected = np.where(out["probability"] >= t, "phishing", "benign")
    np.testing.assert_array_equal(out["prediction"].to_numpy(), expected)


def test_probabilities_are_valid(detector):
    p = detector.predict(EXAMPLE_URLS)["probability"].to_numpy()
    assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()


def test_explain_agrees_with_predict(detector):
    for url in EXAMPLE_URLS:
        e = detector.explain(url)
        p = detector.predict([url])["probability"].iloc[0]
        assert e.probability == pytest.approx(p, abs=1e-5)
        assert len(e.char_attention) == min(len(e.url_norm), detector.max_len)
        # the parts of the score add up to the logit behind the probability
        logit = np.log(e.probability / (1 - e.probability))
        assert sum(e.logit_parts.values()) == pytest.approx(logit, abs=1e-3)


def test_empty_input(detector):
    out = detector.predict(["", "   "])
    assert out.empty
    assert list(out.columns) == ["url", "url_norm", "probability", "prediction"]


def test_metrics_at_tuned_threshold_match_saved_results(detector):
    m = detector.metrics_at(detector.threshold)
    saved = detector.metrics
    for name in ("precision", "recall", "F1", "accuracy"):
        assert m[name] == pytest.approx(saved[name], abs=1e-9), name
