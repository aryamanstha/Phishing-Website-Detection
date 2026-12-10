"""URL normalization and lexical features (src/phishing_website_detection/features.py).

The app runs new URLs through features.py, while the training data was built by
preprocessing.ipynb. If the two drift apart, the app quietly scores URLs differently from
how the models were trained, so the last test compares them on the saved dataset.
"""

import numpy as np
import pytest

from phishing_website_detection.features import normalize_url, url_features


@pytest.mark.parametrize(
    "raw, expected",
    [
        # scheme and www. are removed, whatever the scheme
        ("http://example.com/page", "example.com/page"),
        ("https://www.example.com/page", "example.com/page"),
        ("ftp://files.example.com/a", "files.example.com/a"),
        ("www2.example.com", "example.com"),
        # "www" without a dot is part of the name, not a prefix
        ("wwwexample.com", "wwwexample.com"),
        # the host is lowercased, the path, query and fragment keep their case
        ("HTTPS://WWW.PayPal.COM/Login/Verify", "paypal.com/Login/Verify"),
        ("Example.COM?Q=Yes", "example.com?Q=Yes"),
        ("Example.COM#Top", "example.com#Top"),
        ("EXAMPLE.COM", "example.com"),
        # surrounding whitespace and trailing slashes are removed
        ("  example.com/a/  ", "example.com/a"),
        ("example.com/", "example.com"),
    ],
)
def test_normalize_url(raw, expected):
    assert normalize_url(raw) == expected


def test_normalize_url_is_idempotent():
    for raw in ["HTTPS://WWW.PayPal.COM/Login/", "bit.ly/AbC", "192.168.0.1:8080/x?y=Z"]:
        once = normalize_url(raw)
        assert normalize_url(once) == once


def test_spellings_of_one_address_normalize_the_same():
    spellings = [
        "https://www.example.com/Account/",
        "http://example.com/Account",
        "WWW.EXAMPLE.COM/Account",
        "  example.com/Account/  ",
    ]
    assert {normalize_url(u) for u in spellings} == {"example.com/Account"}


def test_feature_names():
    f = url_features("example.com/a")
    # 29 numeric model features plus the registered domain (for the split) and the TLD
    assert len(f) == 31
    assert {"registered_domain", "tld"} <= f.keys()


def test_brand_outside_registered_domain():
    fake = url_features("paypal.com-secure-login.verify-account.tk/signin/update")
    assert fake["registered_domain"] == "verify-account.tk"
    assert fake["tld"] == "tk"
    assert fake["n_subdomains"] == 2
    assert fake["brand_in_subdomain_or_path"] == 1
    assert fake["n_suspicious_words"] >= 3

    real = url_features("paypal.com/signin")
    assert real["registered_domain"] == "paypal.com"
    assert real["brand_in_subdomain_or_path"] == 0


def test_host_structure_features():
    ip = url_features("192.168.0.1/login.php")
    assert ip["is_ip"] == 1
    assert ip["registered_domain"] == "192.168.0.1"  # falls back to the host
    assert ip["tld"] == "none"

    assert url_features("example.com:8080/a")["has_port"] == 1
    assert url_features("example.com/a")["has_port"] == 0
    assert url_features("bit.ly/abc")["is_shortener"] == 1

    # multi-part public suffixes count as one TLD (Public Suffix List)
    uk = url_features("example.co.uk/x")
    assert uk["tld"] == "co.uk"
    assert uk["registered_domain"] == "example.co.uk"


def test_counts_and_flags():
    url = "login.example.com/a-b_c/@x?y=1&z=%20"
    f = url_features(url)
    assert f["url_len"] == len(url)
    assert f["n_hyphens"] == 1
    assert f["n_underscores"] == 1
    assert f["n_at"] == 1
    assert f["n_ampersand"] == 1
    assert f["url_decoded_changed"] == 1
    assert url_features("example.com")["url_decoded_changed"] == 0


def test_features_match_preprocessing_notebook(processed_dataset):
    """features.py reproduces the normalized URLs and features that preprocessing.ipynb saved."""
    sample = processed_dataset.sample(5000, random_state=0)

    normalized = sample["url"].map(normalize_url)
    mismatched = sample.loc[normalized != sample["url_norm"], ["url", "url_norm"]]
    assert mismatched.empty, f"normalize_url differs from the dataset for:\n{mismatched.head()}"

    computed = [url_features(u) for u in sample["url_norm"]]
    for name in computed[0]:
        got = np.array([f[name] for f in computed])
        stored = sample[name].to_numpy()
        if name in ("registered_domain", "tld"):
            assert (got == stored.astype(str)).all(), name
        else:
            assert np.allclose(got.astype(float), stored.astype(float), rtol=1e-6, atol=1e-9), name
