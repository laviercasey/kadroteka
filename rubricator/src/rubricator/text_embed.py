from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

MODEL_NAME = "cointegrated/rubert-tiny2"
DIM = 312


def _key(titles: list[str], max_len: int) -> str:
    h = hashlib.sha256(("\n".join(titles) + f"|{max_len}|{MODEL_NAME}").encode("utf-8")).hexdigest()
    return h[:16]


def encode_titles(titles: list[str], cache_dir: str | Path, max_len: int = 24, batch: int = 256,
                  hf_cache: str | None = None) -> tuple[np.ndarray, np.ndarray, list[list[str]]]:
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    key = _key(titles, max_len)
    fv, fm, ft = cache / f"titles_{key}.npy", cache / f"mask_{key}.npy", cache / f"pieces_{key}.json"
    if fv.exists() and fm.exists() and ft.exists():
        return np.load(fv), np.load(fm), json.loads(ft.read_text(encoding="utf-8"))

    import torch
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_NAME, cache_dir=hf_cache)
    model = AutoModel.from_pretrained(MODEL_NAME, cache_dir=hf_cache).eval()
    vecs = np.zeros((len(titles), max_len, DIM), dtype=np.float16)
    mask = np.zeros((len(titles), max_len), dtype=bool)
    pieces: list[list[str]] = []
    with torch.no_grad():
        for s in range(0, len(titles), batch):
            chunk = [t if isinstance(t, str) else "" for t in titles[s:s + batch]]
            enc = tok(chunk, padding=True, truncation=True, max_length=max_len + 2, return_tensors="pt")
            hidden = model(**enc).last_hidden_state.numpy()
            for i, ids in enumerate(enc["input_ids"]):
                n = int(enc["attention_mask"][i].sum()) - 2
                n = max(0, min(n, max_len))
                vecs[s + i, :n] = hidden[i, 1:1 + n]
                mask[s + i, :n] = True
                pieces.append(tok.convert_ids_to_tokens(ids[1:1 + n]))
    np.save(fv, vecs)
    np.save(fm, mask)
    ft.write_text(json.dumps(pieces, ensure_ascii=False), encoding="utf-8")
    return vecs, mask, pieces


def merge_pieces(pieces: list[str], scores: np.ndarray) -> list[tuple[str, float]]:
    words: list[tuple[str, float]] = []
    for p, s in zip(pieces, scores):
        if p.startswith("##") and words:
            w, v = words[-1]
            words[-1] = (w + p[2:], v + float(s))
        else:
            words.append((p, float(s)))
    return words
