from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupShuffleSplit, ShuffleSplit

from .audit import audit, fill_rates
from .baselines import PriorModel, TfidfLogReg
from .data import assign_groups, load_catalog, load_series_links
from .evaluate import group_bootstrap, multilabel_metrics, per_class
from .features import FeatureEncoder, mask_like_unlabeled, missing_patterns
from .interpret import completeness_gap, integrated_gradients, leading_attribution_shares, named_attributions, top_tokens
from .model import RubricTransformer
from .rubrics import CLASS_IDS, CLASS_TITLES
from .text_embed import encode_titles
from .train import TemperatureScaler, TrainConfig, f1_thresholds, fit, mc_dropout, predict_logits, set_seed

YCOLS = [f"y_{c}" for c in CLASS_IDS]
MAIN = "Трансформер (основная)"
LR_AUG = "TF-IDF + ЛР, аугментация"
ENSEMBLE = "Ансамбль: трансформер + ЛР"
MAIN_KW = dict(title_mode="pretrained", d=128, word_dropout=0.1)
MAIN_TRAIN = dict(lr=1e-3, weight_decay=1e-3)


def _json(obj, path: Path) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=float), encoding="utf-8")


def split(df: pd.DataFrame, grouped: bool, seed: int = 42):
    idx = np.arange(len(df))
    if grouped:
        tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed).split(idx, groups=df["group"]))
        a, b = next(GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
                    .split(tr, groups=df["group"].iloc[tr]))
    else:
        tr, te = next(ShuffleSplit(n_splits=1, test_size=0.2, random_state=seed).split(idx))
        a, b = next(ShuffleSplit(n_splits=1, test_size=0.15, random_state=seed).split(tr))
    return tr[a], tr[b], te


class NNModel:

    def __init__(self, name: str, enc: FeatureEncoder, seed: int = 42, train_kw: dict | None = None, **kw) -> None:
        self.name, self.enc, self.seed, self.train_kw, self.kw = name, enc, seed, train_kw or {}, kw

    def fit(self, train_df, val_df, epochs: int = 80):
        set_seed(self.seed)
        self.model = RubricTransformer(self.enc.cardinalities, len(CLASS_IDS), self.enc.buckets,
                                       self.enc.max_words, **self.kw)
        tr, va = self.enc.transform(train_df, YCOLS), self.enc.transform(val_df, YCOLS)
        t0 = time.perf_counter()
        self.history = fit(self.model, tr, va, TrainConfig(epochs=epochs, seed=self.seed, **self.train_kw))
        self.train_seconds = time.perf_counter() - t0
        val_logits = predict_logits(self.model, va)
        self.scaler = TemperatureScaler().fit(val_logits, va.y)
        self.thresholds = f1_thresholds(va.y, self.scaler(val_logits))
        self.n_params = sum(p.numel() for p in self.model.parameters())
        return self

    def predict_proba(self, df, raw: bool = False) -> np.ndarray:
        logits = predict_logits(self.model, self.enc.transform(df))
        return 1 / (1 + np.exp(-logits)) if raw else self.scaler(logits)


class SKModel:
    def __init__(self, name: str, est, augment_patterns: np.ndarray | None = None) -> None:
        self.name, self.est, self.aug = name, est, augment_patterns

    def fit(self, train_df, val_df, epochs=None):
        tr = train_df
        if self.aug is not None:
            tr = pd.concat([train_df, mask_like_unlabeled(train_df, self.aug, seed=1)], ignore_index=True)
        y = tr[YCOLS].to_numpy()
        if isinstance(self.est, TfidfLogReg):
            self.est.fit(tr, y, val_df, val_df[YCOLS].to_numpy())
        else:
            self.est.fit(tr, y)
        self.thresholds = f1_thresholds(val_df[YCOLS].to_numpy(), self.est.predict_proba(val_df))
        return self

    def predict_proba(self, df, raw: bool = False) -> np.ndarray:
        return self.est.predict_proba(df)


class EnsembleModel:

    def __init__(self, name: str, members: list) -> None:
        self.name, self.members = name, members

    def fit(self, train_df, val_df, epochs=None):
        self.thresholds = f1_thresholds(val_df[YCOLS].to_numpy(), self.predict_proba(val_df))
        return self

    def predict_proba(self, df, raw: bool = False) -> np.ndarray:
        return np.mean([m.predict_proba(df) for m in self.members], axis=0)


def prepare(data_path: str, cache_dir: str, hf_cache: str | None = None):
    raw = pd.read_excel(data_path, sheet_name=0, dtype=str)
    df = load_catalog(data_path)
    links = load_series_links(data_path)
    df["group"] = assign_groups(df, links)
    df["row"] = np.arange(len(df))
    vec, msk, pieces = encode_titles(df["title"].fillna("").tolist(), cache_dir, hf_cache=hf_cache)
    return raw, df, links, (vec, msk), pieces


def run(data_path: str, out_dir: str, epochs: int = 80, seeds=(42, 43, 44), n_boot: int = 1000,
        cache_dir: str = "data/cache", hf_cache: str | None = None) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw, df, links, store, pieces = prepare(data_path, cache_dir, hf_cache)

    fill_rates(raw, df["labeled"]).to_csv(out / "fill_rates.csv")
    _json(audit(df, raw, links), out / "audit.json")

    lab = df[df["labeled"] & (df["n_classes"] > 0)].reset_index(drop=True)
    unl = df[~df["labeled"]].reset_index(drop=True)
    patterns = missing_patterns(unl)
    tr_i, va_i, te_i = split(lab, grouped=True)
    train, val, test = lab.iloc[tr_i], lab.iloc[va_i], lab.iloc[te_i]
    test_shift = mask_like_unlabeled(test, patterns, seed=7)
    y_te = test[YCOLS].to_numpy()
    split_info = {"train": len(train), "val": len(val), "test": len(test),
                  "train_groups": int(train["group"].nunique()), "test_groups": int(test["group"].nunique()),
                  "group_overlap": int(len(set(train["group"]) & set(test["group"]))),
                  "class_counts_test": {c: int(test[f"y_{c}"].sum()) for c in CLASS_IDS}}
    enc = FeatureEncoder().fit(train)
    enc.title_store = store

    specs = {
        "Частоты разделов": lambda: SKModel("prior", PriorModel()),
        "TF-IDF + ЛР": lambda: SKModel("lr", TfidfLogReg()),
        LR_AUG: lambda: SKModel("lr_aug", TfidfLogReg(), augment_patterns=patterns),
        "Трансформер без предобучения": lambda: NNModel(
            "nn_hash", enc, d=128, gram_dropout=0.3, word_dropout=0.2,
            train_kw=dict(lr=5e-4, weight_decay=1e-2)),
        "Трансформер: только поля": lambda: NNModel("nn_fields", enc, use_title=False, train_kw=MAIN_TRAIN,
                                                    **{k: v for k, v in MAIN_KW.items() if k != "word_dropout"}),
        "Трансформер: только название": lambda: NNModel("nn_title", enc, use_fields=False, train_kw=MAIN_TRAIN, **MAIN_KW),
        "Трансформер без стирания полей": lambda: NNModel("nn_noshift", enc, p_shift=0.0, p_field=0.0,
                                                          train_kw=MAIN_TRAIN, **MAIN_KW),
        MAIN: lambda: NNModel("nn_main", enc, train_kw=MAIN_TRAIN, **MAIN_KW),
    }
    models, results = {}, {}

    def evaluate(name, m):
        results[name] = {"natural": multilabel_metrics(y_te, m.predict_proba(test), m.thresholds),
                         "shifted": multilabel_metrics(y_te, m.predict_proba(test_shift), m.thresholds)}
        if isinstance(m, NNModel):
            results[name].update(epochs=len(m.history), params=m.n_params, train_seconds=m.train_seconds)
        print(f"{name:36s} natural AP {results[name]['natural']['macro_ap']:.3f} F1 "
              f"{results[name]['natural']['micro_f1']:.3f} | shifted AP {results[name]['shifted']['macro_ap']:.3f} "
              f"F1 {results[name]['shifted']['micro_f1']:.3f}", flush=True)

    for name, make in specs.items():
        models[name] = make().fit(train, val, epochs)
        evaluate(name, models[name])
    models[ENSEMBLE] = EnsembleModel(ENSEMBLE, [models[MAIN], models[LR_AUG]]).fit(train, val)
    evaluate(ENSEMBLE, models[ENSEMBLE])
    main, ens = models[MAIN], models[ENSEMBLE]

    seed_runs = {MAIN: [], ENSEMBLE: []}
    for s in seeds:
        m = main if s == seeds[0] else NNModel("nn_main", enc, seed=s, train_kw=MAIN_TRAIN, **MAIN_KW).fit(train, val, epochs)
        e = ens if s == seeds[0] else EnsembleModel(ENSEMBLE, [m, models[LR_AUG]]).fit(train, val)
        seed_runs[MAIN].append(multilabel_metrics(y_te, m.predict_proba(test_shift), m.thresholds))
        seed_runs[ENSEMBLE].append(multilabel_metrics(y_te, e.predict_proba(test_shift), e.thresholds))

    names = [ENSEMBLE, MAIN, LR_AUG, "TF-IDF + ЛР"]
    boot = group_bootstrap(y_te, {n: models[n].predict_proba(test_shift) for n in names},
                           {n: models[n].thresholds for n in names}, test["group"].to_numpy(), n_boot=n_boot,
                           pairs=[(ENSEMBLE, LR_AUG), (MAIN, LR_AUG), (LR_AUG, "TF-IDF + ЛР")])

    p_raw, p_cal = main.predict_proba(test_shift, raw=True), main.predict_proba(test_shift)
    val_shift = mask_like_unlabeled(val, patterns, seed=11)
    shift_scaler = TemperatureScaler().fit(predict_logits(main.model, enc.transform(val_shift, YCOLS)),
                                           val_shift[YCOLS].to_numpy())
    p_cal_shift = shift_scaler(predict_logits(main.model, enc.transform(test_shift)))
    calib = {"temperatures": dict(zip(CLASS_IDS, main.scaler.t.round(3).tolist())),
             "temperatures_shift_val": dict(zip(CLASS_IDS, shift_scaler.t.round(3).tolist())),
             "ece_raw": multilabel_metrics(y_te, p_raw, main.thresholds)["ece"],
             "ece_calibrated": multilabel_metrics(y_te, p_cal, main.thresholds)["ece"],
             "ece_calibrated_shift_val": multilabel_metrics(y_te, p_cal_shift, main.thresholds)["ece"],
             "ece_natural_test": multilabel_metrics(y_te, main.predict_proba(test), main.thresholds)["ece"],
             "reliability": reliability(y_te, p_cal),
             "reliability_shift_val": reliability(y_te, p_cal_shift)}
    classes = per_class(y_te, ens.predict_proba(test_shift), ens.thresholds, [CLASS_TITLES[c] for c in CLASS_IDS])

    rtr, rva, rte = split(lab, grouped=False)
    r_train, r_val, r_test = lab.iloc[rtr], lab.iloc[rva], lab.iloc[rte]
    r_shift = mask_like_unlabeled(r_test, patterns, seed=7)
    enc_r = FeatureEncoder().fit(r_train)
    enc_r.title_store = store
    r_lr = SKModel("lr_aug", TfidfLogReg(), patterns).fit(r_train, r_val)
    r_nn = NNModel("nn_main", enc_r, train_kw=MAIN_TRAIN, **MAIN_KW).fit(r_train, r_val, epochs)
    r_en = EnsembleModel(ENSEMBLE, [r_nn, r_lr]).fit(r_train, r_val)
    y_r = r_test[YCOLS].to_numpy()
    leak = {n: multilabel_metrics(y_r, m.predict_proba(r_shift), m.thresholds)
            for n, m in ((LR_AUG, r_lr), (MAIN, r_nn), (ENSEMBLE, r_en))}
    leak["share_test_groups_seen_in_train"] = float(r_test["group"].isin(set(r_train["group"])).mean())

    e_sh = enc.transform(test_shift, YCOLS)
    _, std_p = mc_dropout(main.model, e_sh, main.scaler, passes=20)
    p_ens = ens.predict_proba(test_shift)
    top = p_ens.argmax(1)
    top_p = p_ens[np.arange(len(top)), top]
    top_sd = std_p[np.arange(len(top)), top]
    correct = y_te[np.arange(len(top)), top] == 1
    flag = (top_sd >= 0.10) | (top_p < 0.5)
    uncertainty = {"flag_rule": "разброс MC Dropout ≥ 0,10 или вероятность первого раздела < 0,5",
                   "flagged_share": float(flag.mean()),
                   "p_at_1_flagged": float(correct[flag].mean()) if flag.any() else None,
                   "p_at_1_confident": float(correct[~flag].mean()),
                   "median_std_correct": float(np.median(top_sd[correct])),
                   "median_std_wrong": float(np.median(top_sd[~correct])),
                   "auc_std_for_errors": float(_auc(~correct, top_sd)),
                   "auc_1_minus_p_for_errors": float(_auc(~correct, 1 - top_p))}

    attr, delta = integrated_gradients(main.model, e_sh, top, steps=128)
    rel_gap = completeness_gap(main.model, e_sh, top, delta)
    rows = test_shift["row"].to_numpy()
    field_pos = attr[:, :8].clip(min=0).sum(1)
    total_pos = attr.clip(min=0).sum(1)
    examples = []
    rng = np.random.default_rng(3)
    for i in rng.choice(len(test_shift), size=16, replace=False):
        r = test_shift.iloc[i]
        pairs = named_attributions(main.model, attr[i], r["title"], pieces[rows[i]])
        examples.append({"title": r["title"], "author": r["author"],
                         "true": [CLASS_TITLES[c] for c in CLASS_IDS if r[f"y_{c}"]],
                         "predicted": CLASS_TITLES[CLASS_IDS[top[i]]], "p": float(top_p[i]),
                         "std": float(top_sd[i]), "tokens": top_tokens(pairs, k=3)})
    interp = {"ig_steps": 128,
              "completeness_max_abs_delta": float(np.abs(delta).max()),
              "completeness_median_abs_delta": float(np.median(np.abs(delta))),
              "completeness_median_rel": float(np.median(rel_gap)),
              "completeness_p95_rel": float(np.percentile(rel_gap, 95)),
              **leading_attribution_shares([
                  top_tokens(named_attributions(main.model, attr[i], test_shift.iloc[i]["title"], pieces[rows[i]]), 1)
                  for i in range(len(test_shift))]),
              "median_field_share_of_positive_attribution": float(np.median(field_pos / np.clip(total_pos, 1e-9, None))),
              "examples": examples}

    suggestions, app = suggest_for_unlabeled(unl, lab, ens, main, enc, pieces)
    suggestions.to_csv(out / "suggestions.csv", index=False)
    torch.save(main.model.state_dict(), out / "model.pt")
    _json({"encoder": enc.to_dict(), "model_kw": MAIN_KW, "temperatures": main.scaler.t.tolist(),
           "thresholds_main": main.thresholds.tolist(), "thresholds_ensemble": ens.thresholds.tolist(),
           "lr_C": models[LR_AUG].est.C, "classes": CLASS_IDS}, out / "model_meta.json")
    summary = {"split": split_info, "results": results, "seeds": seed_runs, "bootstrap": boot,
               "calibration": calib, "per_class": classes, "leakage": leak, "uncertainty": uncertainty,
               "interpretation": interp, "application": app, "lr_C": models[LR_AUG].est.C,
               "lr_C_plain": models["TF-IDF + ЛР"].est.C, "history_main": main.history,
               "history_hash": models["Трансформер без предобучения"].history}
    _json(summary, out / "summary.json")
    return summary


def _auc(y_bool: np.ndarray, score: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(y_bool.astype(int), score) if 0 < y_bool.sum() < len(y_bool) else float("nan")


def reliability(y: np.ndarray, p: np.ndarray, bins: int = 10) -> list[dict]:
    yf, pf = y.ravel(), p.ravel()
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(pf, edges[1:-1]), 0, bins - 1)
    return [{"bin": b, "n": int((idx == b).sum()), "mean_p": float(pf[idx == b].mean()),
             "freq": float(yf[idx == b].mean())} for b in range(bins) if (idx == b).any()]


def suggest_for_unlabeled(unl, lab, ens: EnsembleModel, main: NNModel, enc: FeatureEncoder, pieces):
    p = ens.predict_proba(unl)
    e = enc.transform(unl)
    _, std_p = mc_dropout(main.model, e, main.scaler, passes=20)
    order = np.argsort(-p, 1)
    top = order[:, 0]
    top_p = p[np.arange(len(top)), top]
    top_sd = std_p[np.arange(len(top)), top]
    attr, _ = integrated_gradients(main.model, e, top, steps=64)
    by_group = lab.groupby("group")[YCOLS].max()
    rows = []
    for i in range(len(unl)):
        r = unl.iloc[i]
        above = [k for k in order[i] if p[i, k] >= ens.thresholds[k]][:3]
        pairs = named_attributions(main.model, attr[i], r["title"], pieces[int(r["row"])])
        g = r["group"]
        copy = "; ".join(CLASS_TITLES[c] for c, v in zip(CLASS_IDS, by_group.loc[g]) if v) if g in by_group.index else ""
        rows.append({
            "ID": r["id"], "Название": r["title"], "Автор": r["author"], "Год": r["year"],
            "Раздел 1": CLASS_TITLES[CLASS_IDS[top[i]]], "Вероятность 1": round(float(top_p[i]), 3),
            "Раздел 2": CLASS_TITLES[CLASS_IDS[order[i, 1]]], "Вероятность 2": round(float(p[i, order[i, 1]]), 3),
            "Разделы выше порога": "; ".join(CLASS_TITLES[CLASS_IDS[k]] for k in above),
            "Разброс MC Dropout": round(float(top_sd[i]), 3),
            "На проверку": "да" if (top_sd[i] >= 0.10 or top_p[i] < 0.5) else "нет",
            "Ключевые признаки": ", ".join(n for n, _ in top_tokens(pairs, k=3)),
            "Разделы по копии": copy,
        })
    sug = pd.DataFrame(rows)
    has_copy = sug["Разделы по копии"] != ""
    agree = [r["Раздел 1"] in r["Разделы по копии"].split("; ") for _, r in sug[has_copy].iterrows()]
    app = {"unlabeled": int(len(unl)), "with_copy": int(has_copy.sum()),
           "top1_agrees_with_copy": float(np.mean(agree)) if agree else None,
           "flagged_share": float((sug["На проверку"] == "да").mean()),
           "confident": int((sug["На проверку"] == "нет").sum()),
           "with_any_above_threshold": int((sug["Разделы выше порога"] != "").sum()),
           "top1_distribution": sug["Раздел 1"].value_counts().to_dict(),
           "median_p1": float(sug["Вероятность 1"].median())}
    return sug, app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/diafilm.xlsx")
    ap.add_argument("--out", default="results")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--cache", default="data/cache")
    ap.add_argument("--hf-cache", default=None)
    ap.add_argument("--threads", type=int, help="Число потоков PyTorch на процессоре")
    a = ap.parse_args()
    if a.threads is not None:
        if a.threads < 1:
            ap.error("--threads должно быть положительным")
        torch.set_num_threads(a.threads)
    run(a.data, a.out, epochs=a.epochs, n_boot=a.boot, cache_dir=a.cache, hf_cache=a.hf_cache)


if __name__ == "__main__":
    main()
