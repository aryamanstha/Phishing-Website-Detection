"""URL normalization and the 29 lexical features, as reusable functions.

This is the same code as in preprocessing.ipynb (sections 2-4), moved here so that new URLs
(for example in the web app) are processed exactly like the training data. If you change
the feature definitions in the notebook, change them here too.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from urllib.parse import unquote, urlsplit

import tldextract

SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")
WWW_RE = re.compile(r"^www\d*\.", re.IGNORECASE)


def normalize_url(url: str) -> str:
    """Strip whitespace, scheme and leading www., lowercase the host, drop a trailing '/'."""
    url = str(url).strip()
    url = SCHEME_RE.sub("", url)
    url = WWW_RE.sub("", url)
    # lowercase only the host part (everything before the first / ? or #)
    m = re.search(r"[/?#]", url)
    if m:
        url = url[: m.start()].lower() + url[m.start():]
    else:
        url = url.lower()
    return url.rstrip("/")


# Use the snapshot of the Public Suffix List bundled with tldextract (no network access needed)
extract = tldextract.TLDExtract(suffix_list_urls=())

IP_RE = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")
HEX_IP_RE = re.compile(r"^0x[0-9a-f]+$")

SUSPICIOUS_WORDS = [
    "login", "signin", "sign-in", "logon", "verify", "verification", "account", "update",
    "secure", "security", "banking", "bank", "confirm", "password", "webscr", "cmd=",
    "ebayisapi", "wallet", "billing", "suspend", "unlock", "support", "free", "bonus",
]
BRANDS = [
    "paypal", "apple", "icloud", "amazon", "microsoft", "office365", "outlook", "google",
    "gmail", "facebook", "instagram", "netflix", "ebay", "dropbox", "chase", "wellsfargo",
    "bankofamerica", "citibank", "hsbc", "dhl", "fedex", "usps", "adobe", "yahoo", "linkedin",
    "whatsapp", "steam", "coinbase", "blockchain",
]
SHORTENERS = {
    "bit.ly", "goo.gl", "tinyurl.com", "ow.ly", "t.co", "is.gd", "buff.ly", "adf.ly",
    "bit.do", "cutt.ly", "shorte.st", "tiny.cc", "rb.gy", "x.co", "mcaf.ee", "su.pr",
    "qr.net", "1url.com", "tweez.me", "v.gd", "lnkd.in", "db.tt", "po.st", "s.id",
}


def entropy(s: str) -> float:
    if not s:
        return 0.0
    counts = Counter(s)
    n = len(s)
    return -sum(c / n * math.log2(c / n) for c in counts.values())


def split_url(url: str):
    # urlsplit needs a leading // to recognise the host when there is no scheme
    try:
        parts = urlsplit("//" + url)
        host = parts.hostname or ""
        port = parts.port
    except ValueError:
        host, port, parts = url.split("/")[0], None, None
    path = parts.path if parts else ""
    query = parts.query if parts else ""
    return host, port, path, query


def url_features(url: str) -> dict:
    """Features of a *normalized* URL (see normalize_url)."""
    host, port, path, query = split_url(url)
    ext = extract(host)
    registered = ext.top_domain_under_public_suffix or host  # falls back to IPs / bad hosts
    lower = url.lower()
    rest = lower[len(host):]  # path + query
    n_letters = sum(ch.isalpha() for ch in url)
    n_digits = sum(ch.isdigit() for ch in url)

    return {
        # registered domain is used for the grouped split, not as a model feature
        "registered_domain": registered,
        "tld": ext.suffix or "none",
        # length
        "url_len": len(url),
        "host_len": len(host),
        "path_len": len(path),
        "query_len": len(query),
        # character counts
        "n_dots": url.count("."),
        "n_hyphens": url.count("-"),
        "n_underscores": url.count("_"),
        "n_slashes": url.count("/"),
        "n_at": url.count("@"),
        "n_question": url.count("?"),
        "n_equals": url.count("="),
        "n_ampersand": url.count("&"),
        "n_tilde": url.count("~"),
        "n_percent": url.count("%"),
        "n_digits": n_digits,
        "n_letters": n_letters,
        "digit_ratio": n_digits / len(url) if url else 0.0,
        "host_digit_ratio": sum(ch.isdigit() for ch in host) / len(host) if host else 0.0,
        "n_host_hyphens": host.count("-"),
        # host structure
        "n_subdomains": len(ext.subdomain.split(".")) if ext.subdomain else 0,
        "is_ip": int(bool(IP_RE.match(host) or HEX_IP_RE.match(host))),
        "has_port": int(port is not None),
        "is_shortener": int(registered in SHORTENERS),
        # deception cues
        "has_double_slash_in_path": int("//" in path),
        "n_suspicious_words": sum(w in lower for w in SUSPICIOUS_WORDS),
        "brand_in_subdomain_or_path": int(
            any(b in ext.subdomain or b in rest for b in BRANDS) and ext.domain not in BRANDS
        ),
        "url_decoded_changed": int(unquote(url) != url),
        # randomness
        "host_entropy": entropy(host),
        "url_entropy": entropy(url),
    }
