from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score


def _valid_cols(y):
    return [k for k in range(y.shape[1]) if 0 < y[:, k].sum() < len(y)]


def ece_binary(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    err = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            err += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(err)


def multilabel_metrics(y: np.ndarray, p: np.ndarray, thresholds: np.ndarray) -> dict:
    cols = _valid_cols(y)
    pred = (p >= thresholds[None]).astype(int)
    top1 = p.argmax(1)
    return {
        "micro_f1": float(f1_score(y, pred, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(y[:, cols], pred[:, cols], average="macro", zero_division=0)),
        "macro_ap": float(np.mean([average_precision_score(y[:, k], p[:, k]) for k in cols])),
        "macro_auc": float(np.mean([roc_auc_score(y[:, k], p[:, k]) for k in cols])),
        "p_at_1": float(y[np.arange(len(y)), top1].mean()),
        "ece": float(np.mean([ece_binary(y[:, k], p[:, k]) for k in cols])),
    }


def per_class(y: np.ndarray, p: np.ndarray, thresholds: np.ndarray, names: list[str]) -> list[dict]:
    rows = []
    pred = p >= thresholds[None]
    for k, name in enumerate(names):
        tp = int((pred[:, k] & (y[:, k] == 1)).sum())
        rows.append({
            "class": name, "support": int(y[:, k].sum()),
            "precision": tp / max(1, int(pred[:, k].sum())),
            "recall": tp / max(1, int(y[:, k].sum())),
            "f1": 2 * tp / max(1, int(pred[:, k].sum() + y[:, k].sum())),
            "ap": float(average_precision_score(y[:, k], p[:, k])) if 0 < y[:, k].sum() < len(y) else float("nan"),
            "threshold": float(thresholds[k]),
        })
    return rows


def group_bootstrap(y, probs: dict[str, np.ndarray], thresholds: dict[str, np.ndarray], groups: np.ndarray,
                    metrics=("micro_f1", "macro_ap", "p_at_1"), n_boot: int = 1000, seed: int = 0,
                    pairs: list[tuple[str, str]] | None = None) -> dict:
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.where(inv == g)[0] for g in range(len(uniq))]
    vals = {m: {k: [] for k in metrics} for m in probs}
    diffs = {f"{a} − {b}": {k: [] for k in metrics} for a, b in (pairs or [])}
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([members[g] for g in pick])
        res = {m: multilabel_metrics(y[idx], p[idx], thresholds[m]) for m, p in probs.items()}
        for m in probs:
            for k in metrics:
                vals[m][k].append(res[m][k])
        for a, b in (pairs or []):
            for k in metrics:
                diffs[f"{a} − {b}"][k].append(res[a][k] - res[b][k])
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    out = {m: {k: ci(v) for k, v in d.items()} for m, d in vals.items()}
    out["differences"] = {pr: {k: ci(v) for k, v in d.items()} for pr, d in diffs.items()}
    return out
