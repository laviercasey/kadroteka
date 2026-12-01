from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import OneHotEncoder

from .data import normalize_text
from .features import CAT_FEATURES
from .train import macro_ap

C_GRID = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0)


class PriorModel:

    def fit(self, df: pd.DataFrame, y: np.ndarray) -> "PriorModel":
        self.p_ = y.mean(0)
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return np.tile(self.p_, (len(df), 1))


def _decade(df: pd.DataFrame) -> pd.Series:
    return (df["year_num"] // 10 * 10).astype("Int64").astype(str).replace("<NA>", "нет")


class TfidfLogReg:

    def __init__(self, C: float | None = None, seed: int = 42) -> None:
        self.C = C
        self.seed = seed

    def _cats(self, df):
        c = df[CAT_FEATURES].astype(object).where(df[CAT_FEATURES].notna(), "нет").astype(str)
        c["decade"] = _decade(df)
        return c

    def _design(self, df, fit: bool):
        titles = df["title"].map(normalize_text)
        if fit:
            self.words_ = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
            self.chars_ = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True)
            self.onehot_ = OneHotEncoder(handle_unknown="ignore", min_frequency=2)
            parts = [self.words_.fit_transform(titles), self.chars_.fit_transform(titles),
                     self.onehot_.fit_transform(self._cats(df))]
        else:
            parts = [self.words_.transform(titles), self.chars_.transform(titles),
                     self.onehot_.transform(self._cats(df))]
        return sparse.hstack(parts).tocsr()

    def _model(self, C):
        return OneVsRestClassifier(LogisticRegression(C=C, max_iter=2000, solver="liblinear",
                                                      random_state=self.seed))

    def fit(self, df: pd.DataFrame, y: np.ndarray, val_df: pd.DataFrame | None = None,
            y_val: np.ndarray | None = None) -> "TfidfLogReg":
        X = self._design(df, fit=True)
        if self.C is None:
            Xv = self._design(val_df, fit=False)
            scores = {C: macro_ap(y_val, self._model(C).fit(X, y).predict_proba(Xv)) for C in C_GRID}
            self.C = max(scores, key=scores.get)
            self.c_scores_ = scores
        self.clf_ = self._model(self.C).fit(X, y)
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return self.clf_.predict_proba(self._design(df, fit=False))
