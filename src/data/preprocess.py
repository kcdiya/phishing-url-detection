"""
Cleaning, canonicalisation, deduplication and stratified 70/15/15 splitting
(Sec 3.4 of the interim report). Also builds the character-level vocabulary
used by the CNN / autoencoder (Sec 3.4.1).

Run:
    python src/data/preprocess.py
Outputs:
    data/processed/train.csv, val.csv, test.csv   (url, label, source)
    data/processed/vocab.json
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.utils.config import load_config
from src.utils.logger import get_logger
from src.utils.seed import set_global_seed

logger = get_logger("preprocess")

URL_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.\-]*://")


def canonicalize_url(url: str) -> str:
    """Lower-case scheme/host, strip surrounding whitespace, collapse
    duplicate slashes in the path, remove trailing fragment (#...)."""
    url = url.strip()
    if not URL_RE.match(url):
        url = "http://" + url
    url = url.split("#")[0]
    # lower-case only the scheme+host portion, keep path/query case (may be meaningful)
    m = re.match(r"^([a-zA-Z]+://[^/]+)(.*)$", url)
    if m:
        url = m.group(1).lower() + m.group(2)
    url = re.sub(r"(?<!:)//+", "/", url)
    return url


def build_char_vocab(urls: pd.Series, vocab_size: int, oov_token: str, pad_token: str) -> dict:
    """Character-level vocabulary built from the *training* split only,
    to avoid data leakage. Index 0 is reserved for PAD, 1 for UNK."""
    from collections import Counter

    counter = Counter()
    for u in urls:
        counter.update(u)
    most_common = [ch for ch, _ in counter.most_common(vocab_size - 2)]
    vocab = {pad_token: 0, oov_token: 1}
    for i, ch in enumerate(most_common, start=2):
        vocab[ch] = i
    return vocab


def main():
    cfg = load_config()
    set_global_seed(cfg["seed"])

    merged_path = Path(cfg["paths"]["external_dir"]) / "merged_urls.csv"
    if not merged_path.exists():
        raise FileNotFoundError(
            f"{merged_path} not found. Run `python src/data/download_data.py` first."
        )
    df = pd.read_csv(merged_path)
    logger.info(f"Loaded {len(df)} raw rows")

    # --- cleaning -----------------------------------------------------
    df = df.dropna(subset=["url", "label"]).copy()
    df["url"] = df["url"].astype(str).apply(canonicalize_url)
    df["label"] = df["label"].astype(int)

    min_len = cfg["data"]["min_url_length"]
    max_len = cfg["data"]["max_url_length"]
    before = len(df)
    df = df[df["url"].str.len().between(min_len, max_len * 2)]  # generous upper bound pre-truncation
    logger.info(f"Length filter removed {before - len(df)} rows")

    before = len(df)
    df = df.drop_duplicates(subset="url").reset_index(drop=True)
    logger.info(f"Deduplication removed {before - len(df)} rows; {len(df)} remain")

    logger.info(f"Class balance after cleaning:\n{df['label'].value_counts()}")

    # --- stratified 70/15/15 split (Sec 3.4) ---------------------------
    train_frac = cfg["data"]["train_split"]
    val_frac = cfg["data"]["val_split"]
    test_frac = cfg["data"]["test_split"]
    assert abs(train_frac + val_frac + test_frac - 1.0) < 1e-6

    train_df, temp_df = train_test_split(
        df, train_size=train_frac, stratify=df["label"], random_state=cfg["seed"]
    )
    relative_val = val_frac / (val_frac + test_frac)
    val_df, test_df = train_test_split(
        temp_df, train_size=relative_val, stratify=temp_df["label"], random_state=cfg["seed"]
    )

    processed_dir = Path(cfg["paths"]["processed_dir"])
    train_df.to_csv(processed_dir / "train.csv", index=False)
    val_df.to_csv(processed_dir / "val.csv", index=False)
    test_df.to_csv(processed_dir / "test.csv", index=False)
    logger.info(
        f"Split sizes -> train: {len(train_df)}, val: {len(val_df)}, test: {len(test_df)}"
    )

    # --- character vocabulary (train split only) -----------------------
    vocab = build_char_vocab(
        train_df["url"],
        vocab_size=cfg["tokenizer"]["vocab_size"],
        oov_token=cfg["tokenizer"]["oov_token"],
        pad_token=cfg["tokenizer"]["pad_token"],
    )
    with open(processed_dir / "vocab.json", "w", encoding="utf-8") as f:
        json.dump(vocab, f, indent=2)
    logger.info(f"Vocabulary size: {len(vocab)} -> {processed_dir / 'vocab.json'}")


if __name__ == "__main__":
    main()
