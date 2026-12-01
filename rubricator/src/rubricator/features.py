from __future__ import annotations

import zlib
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data import normalize_text

NUM_FEATURES = ["year_num", "frames_num"]
CAT_FEATURES = ["studio", "author_norm", "color", "frame_type", "catcode_kind", "shifr_prefix"]
SHIFT_FEATURES = ["frames_num", "color", "frame_type", "catcode_kind", "shifr_prefix"]

UNK, MISSING = 0, 1
PAD = 0


def _is_missing(v) -> bool:
    return v is None or v is pd.NA or (isinstance(v, float) and np.isnan(v)) or v == "" or v == "none"


def word_ngrams(word: str, n_min: int = 3, n_max: int = 5) -> list[str]:
    w = f"<{word}>"
    grams = [w]
    for n in range(n_min, n_max + 1):
        grams += [w[i:i + n] for i in range(len(w) - n + 1)]
    return grams


def hash_gram(gram: str, buckets: int) -> int:
    return zlib.crc32(gram.encode("utf-8")) % (buckets - 1) + 1


@dataclass
class Encoded:
    x_num: np.ndarray
    num_missing: np.ndarray
    x_cat: np.ndarray
    title: np.ndarray
    y: np.ndarray | None
    title_vec: np.ndarray | None = None
    title_mask: np.ndarray | None = None

    def __len__(self):
        return len(self.x_num)

    def subset(self, idx) -> "Encoded":
        opt = lambda a: None if a is None else a[idx]
        return Encoded(self.x_num[idx], self.num_missing[idx], self.x_cat[idx], self.title[idx],
                       opt(self.y), opt(self.title_vec), opt(self.title_mask))


@dataclass
class FeatureEncoder:
    max_words: int = 16
    max_grams: int = 24
    buckets: int = 2 ** 15
    min_count: int = 2
    vocabs: dict = field(default_factory=dict)
    num_stats: dict = field(default_factory=dict)
    title_store: tuple | None = field(default=None, repr=False)

    def fit(self, df: pd.DataFrame) -> "FeatureEncoder":
        for c in CAT_FEATURES:
            counts = df[c].dropna().value_counts()
            counts = counts[counts.index.map(lambda v: not _is_missing(v))]
            keep = counts[counts >= self.min_count].index.tolist()
            self.vocabs[c] = {v: i + 2 for i, v in enumerate(sorted(keep))}
        for c in NUM_FEATURES:
            v = df[c].astype(float)
            self.num_stats[c] = (float(np.nanmean(v)), float(np.nanstd(v) or 1.0))
        return self

    @property
    def cardinalities(self) -> list[int]:
        return [len(self.vocabs[c]) + 2 for c in CAT_FEATURES]

    def _title_ids(self, title) -> np.ndarray:
        out = np.full((self.max_words, self.max_grams), PAD, dtype=np.int64)
        for i, w in enumerate(normalize_text(title).split()[: self.max_words]):
            ids = [hash_gram(g, self.buckets) for g in word_ngrams(w)][: self.max_grams]
            out[i, : len(ids)] = ids
        return out

    def transform(self, df: pd.DataFrame, label_cols: list[str] | None = None) -> Encoded:
        n = len(df)
        x_num = np.zeros((n, len(NUM_FEATURES)), dtype=np.float32)
        miss = np.zeros((n, len(NUM_FEATURES)), dtype=bool)
        for j, c in enumerate(NUM_FEATURES):
            v = df[c].astype(float).to_numpy()
            mu, sd = self.num_stats[c]
            miss[:, j] = np.isnan(v)
            x_num[:, j] = np.where(miss[:, j], 0.0, (v - mu) / sd)
        x_cat = np.zeros((n, len(CAT_FEATURES)), dtype=np.int64)
        for j, c in enumerate(CAT_FEATURES):
            voc = self.vocabs[c]
            x_cat[:, j] = [MISSING if _is_missing(v) else voc.get(v, UNK) for v in df[c].tolist()]
        title = np.stack([self._title_ids(t) for t in df["title"].tolist()]) if n else \
            np.zeros((0, self.max_words, self.max_grams), dtype=np.int64)
        y = df[label_cols].to_numpy(dtype=np.float32) if label_cols else None
        tv = tm = None
        if self.title_store is not None:
            rows = df["row"].to_numpy()
            tv, tm = self.title_store[0][rows], self.title_store[1][rows]
        return Encoded(x_num, miss, x_cat, title, y, tv, tm)

    def to_dict(self) -> dict:
        return {"max_words": self.max_words, "max_grams": self.max_grams, "buckets": self.buckets,
                "min_count": self.min_count, "vocabs": self.vocabs, "num_stats": self.num_stats}

    @classmethod
    def from_dict(cls, d: dict) -> "FeatureEncoder":
        return cls(d["max_words"], d["max_grams"], d["buckets"], d["min_count"], d["vocabs"], d["num_stats"])


def missing_patterns(df: pd.DataFrame) -> np.ndarray:
    return np.column_stack([df[c].map(_is_missing).to_numpy() for c in SHIFT_FEATURES])


def mask_like_unlabeled(df: pd.DataFrame, patterns: np.ndarray, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    out = df.copy()
    pick = patterns[rng.integers(0, len(patterns), size=len(df))]
    for j, c in enumerate(SHIFT_FEATURES):
        empty = "none" if c == "catcode_kind" else np.nan
        col = out[c].astype(object)
        col[pick[:, j]] = empty
        out[c] = col
    return out
