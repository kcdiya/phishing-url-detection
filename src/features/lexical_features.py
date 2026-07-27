"""
Fast lexical/statistical URL features (Sec 3.4.1 of the interim report).
Deliberately avoids any live network lookups (e.g. WHOIS) to keep inference
latency low, per Sec 3.4.1: "Slow external lookup features... will be
avoided because they may increase latency."

Run:
    python src/features/lexical_features.py
Outputs:
    data/processed/{train,val,test}_lexical.csv
"""
from __future__ import annotations

import math
import re
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import tldextract

from src.utils.config import load_config
from src.utils.logger import get_logger

logger = get_logger("lexical_features")

SUSPICIOUS_WORDS = [
    "login", "verify", "secure", "account", "update", "bank", "confirm",
    "signin", "webscr", "ebayisapi", "paypal", "billing", "suspend", "wp-admin",
    "password", "authenticate",
]
IP_RE = re.compile(r"^(?:\d{1,3}\.){3}\d{1,3}$")

# Use tldextract's bundled offline public-suffix snapshot rather than
# fetching over the network -- keeps feature extraction fast, deterministic
# and usable with no internet access (Sec 3.4.1: "avoid slow external lookups").
_TLD_EXTRACTOR = tldextract.TLDExtract(suffix_list_urls=())


def shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    freq = {ch: s.count(ch) for ch in set(s)}
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in freq.values())


def extract_features(url: str) -> dict:
    parsed = urlparse(url)
    hostname = parsed.hostname or ""
    path = parsed.path or ""
    ext = _TLD_EXTRACTOR(url)
    subdomain = ext.subdomain or ""

    letters = sum(c.isalpha() for c in url)
    digits = sum(c.isdigit() for c in url)

    return {
        "url_length": len(url),
        "hostname_length": len(hostname),
        "path_length": len(path),
        "num_dots": url.count("."),
        "num_hyphens": url.count("-"),
        "num_digits": digits,
        "num_special_chars": len(re.findall(r"[^a-zA-Z0-9./:\-]", url)),
        "num_subdomains": len(subdomain.split(".")) if subdomain else 0,
        "path_depth": path.count("/"),
        "has_https": int(parsed.scheme == "https"),
        "has_ip_address": int(bool(IP_RE.match(hostname))),
        "has_at_symbol": int("@" in url),
        "has_double_slash_redirect": int(url.rfind("//") > 7),
        "num_suspicious_words": sum(w in url.lower() for w in SUSPICIOUS_WORDS),
        "shannon_entropy": shannon_entropy(url),
        "digit_letter_ratio": digits / letters if letters else 0.0,
    }


def build_feature_frame(urls: pd.Series) -> pd.DataFrame:
    return pd.DataFrame(urls.apply(extract_features).tolist())


def main():
    cfg = load_config()
    processed_dir = Path(cfg["paths"]["processed_dir"])
    for split in ["train", "val", "test"]:
        path = processed_dir / f"{split}.csv"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run src/data/preprocess.py first.")
        df = pd.read_csv(path)
        feats = build_feature_frame(df["url"])
        feats["label"] = df["label"].values
        out_path = processed_dir / f"{split}_lexical.csv"
        feats.to_csv(out_path, index=False)
        logger.info(f"{split}: wrote {feats.shape} -> {out_path}")


if __name__ == "__main__":
    main()
