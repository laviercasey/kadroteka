from __future__ import annotations

import copy
import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize
from sklearn.metrics import average_precision_score

from .features import Encoded
from .model import RubricTransformer


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _tensors(e: Encoded, idx=None):
    sl = slice(None) if idx is None else idx
    out = (torch.as_tensor(e.x_num[sl]), torch.as_tensor(e.num_missing[sl]),
           torch.as_tensor(e.x_cat[sl]), torch.as_tensor(e.title[sl]))
    if e.title_vec is not None:
        out += (torch.as_tensor(e.title_vec[sl]).float(), torch.as_tensor(e.title_mask[sl]))
    return out


def macro_ap(y: np.ndarray, p: np.ndarray) -> float:
    cols = [k for k in range(y.shape[1]) if 0 < y[:, k].sum() < len(y)]
    return float(np.mean([average_precision_score(y[:, k], p[:, k]) for k in cols]))


@dataclass
class TrainConfig:
    epochs: int = 80
    batch_size: int = 128
    lr: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 10
    seed: int = 42
    verbose: bool = False


@torch.no_grad()
def predict_logits(model: RubricTransformer, e: Encoded, batch: int = 1024) -> np.ndarray:
    model.eval()
    out = []
    for s in range(0, len(e), batch):
        out.append(model(*_tensors(e, slice(s, s + batch))).numpy())
    return np.concatenate(out)


def fit(model: RubricTransformer, train: Encoded, val: Encoded, cfg: TrainConfig) -> list[dict]:
    set_seed(cfg.seed)
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        (no_decay if p.ndim < 2 or name.startswith("cat.embedding") else decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": cfg.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=cfg.lr)
    y = torch.as_tensor(train.y)
    g = torch.Generator().manual_seed(cfg.seed)
    best, best_state, stale, hist = -1.0, copy.deepcopy(model.state_dict()), 0, []
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        perm = torch.randperm(len(train), generator=g)
        losses = []
        for s in range(0, len(train), cfg.batch_size):
            idx = perm[s:s + cfg.batch_size]
            logits = model(*_tensors(train, idx.numpy()))
            loss = F.binary_cross_entropy_with_logits(logits, y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        score = macro_ap(val.y, 1 / (1 + np.exp(-predict_logits(model, val))))
        hist.append({"epoch": epoch, "loss": float(np.mean(losses)), "val_macro_ap": score})
        if cfg.verbose:
            print(f"эпоха {epoch:3d}  loss {np.mean(losses):.4f}  val macro-AP {score:.4f}")
        if score > best + 1e-4:
            best, best_state, stale = score, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= cfg.patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return hist


class TemperatureScaler:

    def __init__(self) -> None:
        self.t: np.ndarray | None = None

    def fit(self, logits: np.ndarray, y: np.ndarray) -> "TemperatureScaler":
        logits = np.asarray(logits, dtype=np.float64)
        ts = []
        for k in range(logits.shape[1]):
            z, t = logits[:, k], y[:, k]

            def nll(log_t, z=z, t=t):
                s = z / np.exp(log_t[0])
                return float(np.mean(np.logaddexp(0, s) - t * s))

            ts.append(float(np.exp(minimize(nll, [0.0], method="L-BFGS-B", bounds=[(-3, 3)]).x[0])))
        self.t = np.array(ts)
        return self

    def __call__(self, logits: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-logits / self.t[None]))


def f1_thresholds(y: np.ndarray, p: np.ndarray, grid=np.linspace(0.05, 0.95, 91)) -> np.ndarray:
    th = []
    for k in range(y.shape[1]):
        best_t, best_f = 0.5, -1.0
        for t in grid:
            pred = p[:, k] >= t
            tp = (pred & (y[:, k] == 1)).sum()
            f = 2 * tp / max(1, pred.sum() + y[:, k].sum())
            if f > best_f:
                best_t, best_f = t, f
        th.append(best_t)
    return np.array(th)


@torch.no_grad()
def mc_dropout(model: RubricTransformer, e: Encoded, scaler: TemperatureScaler, passes: int = 20,
               seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    torch.manual_seed(seed)
    model.eval()
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.train()
    p_shift, p_field = model.p_shift, model.p_field
    model.p_shift = model.p_field = 0.0
    try:
        probs = np.stack([scaler(predict_logits_mc(model, e)) for _ in range(passes)])
    finally:
        model.p_shift, model.p_field = p_shift, p_field
        model.eval()
    return probs.mean(0), probs.std(0)


@torch.no_grad()
def predict_logits_mc(model: RubricTransformer, e: Encoded, batch: int = 1024) -> np.ndarray:
    out = []
    for s in range(0, len(e), batch):
        out.append(model(*_tensors(e, slice(s, s + batch))).numpy())
    return np.concatenate(out)
