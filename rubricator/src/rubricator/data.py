from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from .rubrics import CLASS_IDS, classes_for_record

PLACEHOLDER = "нет значения"
MAIN_SHEET = 0
SERIES_SHEET = "Нормализация"

COLUMNS = {
    "title": "Название", "author": "Автор", "year": "Год", "studio": "Студия",
    "color": "Цвет", "frame_type": "Тип кадра", "frames": "Кадры", "catcode": "Каткод",
    "shifr": "Шифр", "origin": "Происхождение экземпляра", "rubric": "Рубрика", "id": "ID",
    "entered": "Дата ввода записи", "dfex": "dfex",
}

_PART = re.compile(
    r"(\bч\.?\s*\d+|\bчасть\s+\w+|\bв\s+(двух|трех|трёх|четырех|пяти|\d+)\s+част\w*|\(\s*ч[^)]*\)|"
    r"\bвып\.?\s*\d+|\bвыпуск\s+\w+|\bфильм\s+\w+(-\w+)?\b|\d+\s*ч\.)",
    re.IGNORECASE,
)


def normalize_text(value) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)) or value is pd.NA:
        return ""
    s = str(value).lower().replace("ё", "е")
    s = re.sub(r"[^0-9a-zа-я]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def title_base(title) -> str:
    s = str(title) if title is not None else ""
    s = _PART.sub(" ", s)
    return normalize_text(s)


def parse_year(value) -> float:
    if value is None or (isinstance(value, float) and np.isnan(value)) or value is pd.NA:
        return np.nan
    m = re.search(r"(19\d\d)", str(value))
    if not m:
        return np.nan
    y = int(m.group(1))
    return float(y) if 1925 <= y <= 1995 else np.nan


def catcode_kind(value) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)) or value is pd.NA:
        return "none"
    s = str(value).strip()
    if re.fullmatch(r"Д-\d{1,4}-\d{2}", s):
        return "std"
    if re.match(r"Д-\d{1,4}\s", s):
        return "dated"
    if re.fullmatch(r"\d+", s):
        return "digits"
    return "other"


def load_catalog(path: str | Path) -> pd.DataFrame:
    raw = pd.read_excel(path, sheet_name=MAIN_SHEET, dtype=str)
    df = raw.mask(raw.eq(PLACEHOLDER), np.nan)
    df = df.rename(columns={v: k for k, v in COLUMNS.items()})
    for c in ("title", "author", "studio", "color", "frame_type", "catcode", "shifr", "origin", "rubric"):
        df[c] = df[c].where(df[c].isna(), df[c].astype(str).str.strip())
    df["year_num"] = df["year"].map(parse_year)
    df["frames_num"] = pd.to_numeric(df["frames"], errors="coerce")
    df.loc[(df["frames_num"] <= 0) | (df["frames_num"] > 150), "frames_num"] = np.nan
    df.loc[~df["color"].isin(["цв", "чб"]), "color"] = np.nan
    df["catcode_kind"] = df["catcode"].map(catcode_kind)
    df["shifr_prefix"] = df["shifr"].str.extract(r"^(\d\d-\d)")[0]
    df["title_base"] = df["title"].map(title_base)
    df["author_norm"] = df["author"].map(normalize_text)
    df["labeled"] = df["rubric"].notna()
    labels = df["rubric"].map(classes_for_record)
    for c in CLASS_IDS:
        df[f"y_{c}"] = labels.map(lambda s, c=c: int(c in s)).astype(int)
    df["n_classes"] = df[[f"y_{c}" for c in CLASS_IDS]].sum(axis=1)
    return df


def load_series_links(path: str | Path) -> pd.DataFrame:
    s = pd.read_excel(path, sheet_name=SERIES_SHEET, dtype=str)
    return s.rename(columns={"ID-diafilm": "id", "Метод": "method"})


class _DSU:
    def __init__(self, items):
        self.p = {x: x for x in items}

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def assign_groups(df: pd.DataFrame, links: pd.DataFrame | None = None) -> pd.Series:
    ids = df["id"].tolist()
    dsu = _DSU(ids)
    key = df["author_norm"].fillna("") + "|" + df["title_base"].fillna("")
    first = {}
    for i, k in zip(ids, key):
        if k in first:
            dsu.union(first[k], i)
        else:
            first[k] = i
    if links is not None:
        known = set(ids)
        for _, row in links.iterrows():
            for nb in (row.get("previous"), row.get("next")):
                if isinstance(nb, str) and nb in known and row["id"] in known:
                    dsu.union(row["id"], nb)
    roots = pd.Series([dsu.find(i) for i in ids], index=df.index)
    return pd.Series(pd.factorize(roots)[0], index=df.index, name="group")
