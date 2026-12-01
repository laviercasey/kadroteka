from __future__ import annotations

import numpy as np
import pandas as pd

from .data import PLACEHOLDER
from .rubrics import CLASS_IDS, rubric_stats


def fill_rates(raw: pd.DataFrame, labeled: pd.Series) -> pd.DataFrame:
    filled = raw.notna() & (raw != PLACEHOLDER)
    return pd.DataFrame({
        "all": filled.mean(),
        "labeled": filled[labeled.values].mean(),
        "unlabeled": filled[~labeled.values].mean(),
        "placeholder": (raw == PLACEHOLDER).sum(),
        "empty": raw.isna().sum(),
    })


def year_anomalies(df: pd.DataFrame) -> dict:
    raw = df["year"].dropna().astype(str)
    num = pd.to_numeric(raw, errors="coerce")
    bad_format = raw[num.isna()]
    out_of_range = raw[(num < 1925) | (num > 1995)]
    return {
        "missing": int(df["year"].isna().sum()),
        "non_numeric": int(len(bad_format)),
        "non_numeric_examples": sorted(bad_format.unique().tolist())[:10],
        "out_of_range": int(len(out_of_range)),
        "out_of_range_examples": sorted(out_of_range.unique().tolist())[:10],
        "unusable_after_parsing": int(df["year_num"].isna().sum()),
    }


def catcode_consistency(df: pd.DataFrame) -> dict:
    kinds = df["catcode_kind"].value_counts().to_dict()
    std = df[df["catcode_kind"] == "std"]
    yy = std["catcode"].str.extract(r"-(\d{2})$")[0].astype(float) + 1900
    ok = std["year_num"].notna()
    diff = (std["year_num"] - yy)[ok]
    return {
        "kinds": {k: int(v) for k, v in kinds.items()},
        "std_with_year": int(ok.sum()),
        "year_match": int((diff == 0).sum()),
        "year_mismatch": int((diff != 0).sum()),
        "mismatch_minus_one": int((diff == -1).sum()),
        "mismatch_abs_ge_5": int((diff.abs() >= 5).sum()),
    }


def mixed_field_semantics(df: pd.DataFrame, raw: pd.DataFrame) -> dict:
    g = raw["ГФФ"].dropna().astype(str)
    is_year = g.str.fullmatch(r"20\d\d")
    is_code = g.str.fullmatch(r"\d")
    return {"gff_year_like": int(is_year.sum()), "gff_code_like": int(is_code.sum()),
            "gff_other": int((~is_year & ~is_code).sum())}


def value_anomalies(df: pd.DataFrame, raw: pd.DataFrame) -> dict:
    color_raw = raw["Цвет"].replace(PLACEHOLDER, np.nan).dropna()
    frames_raw = pd.to_numeric(raw["Кадры"].replace(PLACEHOLDER, np.nan), errors="coerce")
    ft = raw["Тип кадра"].dropna()
    valid_ft = {"рис.", "илл.", "фото", "кинокадр", "док.", "кук.", "репр.", "рис с фото"}
    return {
        "color_invalid": color_raw[~color_raw.isin(["цв", "чб"])].value_counts().to_dict(),
        "frame_type_invalid": ft[~ft.isin(valid_ft)].value_counts().to_dict(),
        "frames_zero": int((frames_raw == 0).sum()),
        "frames_over_100": int((frames_raw > 100).sum()),
        "frames_median": float(frames_raw.median()),
    }


def duplicates_and_series(df: pd.DataFrame, links: pd.DataFrame) -> dict:
    sizes = df["group"].value_counts()
    labeled = df[df["labeled"] & (df["n_classes"] > 0)]
    ycols = [f"y_{c}" for c in CLASS_IDS]
    same = []
    for _, idx in labeled.groupby("group").groups.items():
        if len(idx) > 1:
            ys = labeled.loc[idx, ycols].to_numpy()
            same.append(bool((ys == ys[0]).all()))
    gl = df.groupby("group")["labeled"].agg(["any", "all"])
    mixed = gl[gl["any"] & ~gl["all"]].index
    return {
        "series_links": {k: int(v) for k, v in links["method"].value_counts().items()},
        "groups": int(df["group"].nunique()),
        "multi_record_groups": int((sizes > 1).sum()),
        "records_in_multi_groups": int(sizes[sizes > 1].sum()),
        "largest_group": int(sizes.max()),
        "labeled_multi_groups": len(same),
        "labeled_groups_identical_classes": float(np.mean(same)) if same else float("nan"),
        "unlabeled_with_labeled_sibling": int(((~df["labeled"]) & df["group"].isin(mixed)).sum()),
    }


def audit(df: pd.DataFrame, raw: pd.DataFrame, links: pd.DataFrame) -> dict:
    return {
        "records": int(len(df)),
        "fields": int(raw.shape[1]),
        "ids_unique": bool(df["id"].is_unique),
        "labeled": int(df["labeled"].sum()),
        "labeled_with_class": int((df["labeled"] & (df["n_classes"] > 0)).sum()),
        "entered_by_year": {str(k): int(v) for k, v in raw["Дата ввода записи"].value_counts().sort_index().items()},
        "year": year_anomalies(df),
        "catcode": catcode_consistency(df),
        "gff": mixed_field_semantics(df, raw),
        "values": value_anomalies(df, raw),
        "rubrics": rubric_stats(df["rubric"].dropna().tolist()),
        "class_counts": {c: int(df.loc[df["labeled"], f"y_{c}"].sum()) for c in CLASS_IDS},
        "duplicates": duplicates_and_series(df, links),
    }
