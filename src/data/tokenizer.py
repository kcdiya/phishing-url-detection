"""Character-level tokeniser: turns raw URL strings into fixed-length
integer sequences for the CNN / CAE branches (Sec 3.4.1)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class CharTokenizer:
    def __init__(self, vocab: dict, max_len: int, oov_token: str = "<UNK>", pad_token: str = "<PAD>"):
        self.vocab = vocab
        self.max_len = max_len
        self.oov_id = vocab[oov_token]
        self.pad_id = vocab[pad_token]

    @classmethod
    def load(cls, vocab_path: str, max_len: int) -> "CharTokenizer":
        with open(vocab_path, "r", encoding="utf-8") as f:
            vocab = json.load(f)
        return cls(vocab, max_len)

    def encode(self, url: str) -> list[int]:
        ids = [self.vocab.get(ch, self.oov_id) for ch in url[: self.max_len]]
        if len(ids) < self.max_len:
            ids = ids + [self.pad_id] * (self.max_len - len(ids))
        return ids

    def transform(self, urls) -> np.ndarray:
        return np.array([self.encode(u) for u in urls], dtype=np.int32)

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)
