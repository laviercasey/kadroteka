from __future__ import annotations

import numpy as np
import torch

from .data import normalize_text
from .features import CAT_FEATURES, MISSING, NUM_FEATURES, Encoded
from .model import RubricTransformer
from .text_embed import merge_pieces
from .train import _tensors

FIELD_TITLES = {
    "year_num": "год", "frames_num": "число кадров", "studio": "студия", "author_norm": "автор",
    "color": "цвет", "frame_type": "тип кадра", "catcode_kind": "формат каткода", "shifr_prefix": "шифр",
}


def integrated_gradients(model: RubricTransformer, e: Encoded, cls: np.ndarray, steps: int = 128,
                         batch: int = 512):
    if len(e) > batch:
        parts = [integrated_gradients(model, e.subset(np.arange(s, min(s + batch, len(e)))),
                                      cls[s:s + batch], steps, batch) for s in range(0, len(e), batch)]
        return np.concatenate([a for a, _ in parts]), np.concatenate([d for _, d in parts])
    model.eval()
    with torch.no_grad():
        inputs = _tensors(e)
        tokens, mask = model.embed(*inputs)
        blank = [torch.zeros_like(inputs[0]), torch.ones_like(inputs[1]),
                 torch.full_like(inputs[2], MISSING), torch.zeros_like(inputs[3])]
        if len(inputs) > 4:
            blank += [torch.zeros_like(inputs[4]), inputs[5]]
        base, _ = model.embed(*blank)
    idx = torch.as_tensor(cls, dtype=torch.long)
    alphas = torch.linspace(0, 1, steps + 1)
    w = torch.full_like(alphas, 1 / steps)
    w[0] = w[-1] = 0.5 / steps
    grad = torch.zeros_like(tokens)
    for a, wt in zip(alphas, w):
        x = (base + a * (tokens - base)).requires_grad_(True)
        out = model.forward_tokens(x, mask).gather(1, idx[:, None]).sum()
        grad += wt * torch.autograd.grad(out, x)[0]
    attr = ((tokens - base) * grad).sum(-1)
    with torch.no_grad():
        f1 = model.forward_tokens(tokens, mask).gather(1, idx[:, None])[:, 0]
        f0 = model.forward_tokens(base, mask).gather(1, idx[:, None])[:, 0]
    attr = attr.masked_fill(~mask, 0.0)
    delta = attr.sum(1) - (f1 - f0)
    return attr.detach().numpy(), delta.numpy()


def completeness_gap(model: RubricTransformer, e: Encoded, cls: np.ndarray, delta: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        inputs = _tensors(e)
        tokens, mask = model.embed(*inputs)
        blank = [torch.zeros_like(inputs[0]), torch.ones_like(inputs[1]),
                 torch.full_like(inputs[2], MISSING), torch.zeros_like(inputs[3])]
        if len(inputs) > 4:
            blank += [torch.zeros_like(inputs[4]), inputs[5]]
        base, _ = model.embed(*blank)
        idx = torch.as_tensor(cls, dtype=torch.long)[:, None]
        span = (model.forward_tokens(tokens, mask).gather(1, idx) - model.forward_tokens(base, mask).gather(1, idx))[:, 0]
    return np.abs(delta) / np.clip(np.abs(span.numpy()), 1e-6, None)


def named_attributions(model: RubricTransformer, attr_row: np.ndarray, title: str,
                       pieces: list[str] | None = None) -> list[tuple[str, float]]:
    out: list[tuple[str, float]] = []
    pos = 0
    if model.use_fields:
        for c in NUM_FEATURES + CAT_FEATURES:
            out.append((FIELD_TITLES[c], float(attr_row[pos])))
            pos += 1
    if model.use_title:
        if model.title_mode == "pretrained":
            pcs = pieces or []
            out += [(f"«{w}»", v) for w, v in merge_pieces(pcs, attr_row[pos:pos + len(pcs)])]
        else:
            words = normalize_text(title).split()[: model.title.position.shape[0]]
            out += [(f"«{w}»", float(attr_row[pos + i])) for i, w in enumerate(words)]
    return out


FUNCTION_WORDS = {"для", "при", "над", "под", "без", "как", "что", "или", "про", "его", "её", "их", "the", "and", "of"}


def _is_word(name: str) -> bool:
    if not name.startswith("«"):
        return True
    word = "".join(ch for ch in name if ch.isalnum())
    return len(word) > 2 and word.lower() not in FUNCTION_WORDS


def top_tokens(pairs: list[tuple[str, float]], k: int = 3) -> list[tuple[str, float]]:
    words = [(n, v) for n, v in pairs if _is_word(n)]
    return [(n, v) for n, v in sorted(words, key=lambda t: -t[1])[:k] if v > 0]


def leading_attribution_shares(rankings: list[list[tuple[str, float]]]) -> dict[str, float]:
    return {
        "share_title_word_in_top1": float(np.mean([bool(row) and row[0][0].startswith("«") for row in rankings])),
        "share_without_positive_token": float(np.mean([not row for row in rankings])),
    }
