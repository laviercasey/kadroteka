from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .features import MISSING, NUM_FEATURES, SHIFT_FEATURES, CAT_FEATURES


class NumericTokenizer(nn.Module):

    def __init__(self, n: int, d: int) -> None:
        super().__init__()
        bound = 1 / math.sqrt(d)
        self.weight = nn.Parameter(torch.empty(n, d).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.empty(n, d).uniform_(-bound, bound))
        self.missing = nn.Parameter(torch.empty(n, d).uniform_(-bound, bound))

    def forward(self, x: Tensor, miss: Tensor) -> Tensor:
        tok = x[..., None] * self.weight[None] + self.bias[None]
        return torch.where(miss[..., None], self.missing[None].expand_as(tok), tok)


class CategoricalTokenizer(nn.Module):
    def __init__(self, cardinalities: list[int], d: int) -> None:
        super().__init__()
        self.register_buffer("offsets", torch.tensor([0] + list(cardinalities[:-1])).cumsum(0), persistent=False)
        self.embedding = nn.Embedding(sum(cardinalities), d)
        self.bias = nn.Parameter(torch.zeros(len(cardinalities), d))
        nn.init.normal_(self.embedding.weight, std=1 / math.sqrt(d))

    def forward(self, x: Tensor) -> Tensor:
        return self.embedding(x + self.offsets[None]) + self.bias[None]


class TitleEncoder(nn.Module):

    def __init__(self, buckets: int, d: int, max_words: int, gram_dropout: float = 0.0,
                 word_dropout: float = 0.0) -> None:
        super().__init__()
        self.gram_dropout, self.word_dropout = gram_dropout, word_dropout
        self.grams = nn.Embedding(buckets, d, padding_idx=0)
        self.position = nn.Parameter(torch.zeros(max_words, d))
        nn.init.normal_(self.grams.weight, std=1 / math.sqrt(d))
        with torch.no_grad():
            self.grams.weight[0].zero_()

    def forward(self, ids: Tensor) -> tuple[Tensor, Tensor]:
        present = ids > 0
        if self.training and self.gram_dropout > 0:
            present = present & (torch.rand(ids.shape, device=ids.device) >= self.gram_dropout)
        if self.training and self.word_dropout > 0:
            keep = torch.rand(ids.shape[:2], device=ids.device) >= self.word_dropout
            present = present & keep[..., None]
        emb = self.grams(ids) * present[..., None]
        count = present.sum(-1, keepdim=True).clamp(min=1)
        words = emb.sum(-2) / count + self.position[None]
        word_mask = present.any(-1)
        return words, word_mask


class PretrainedTitleProjector(nn.Module):

    def __init__(self, in_dim: int, d: int, max_len: int, word_dropout: float = 0.0) -> None:
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, d))
        self.position = nn.Parameter(torch.zeros(max_len, d))
        self.word_dropout = word_dropout

    def forward(self, vec: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
        if self.training and self.word_dropout > 0:
            mask = mask & (torch.rand(mask.shape, device=mask.device) >= self.word_dropout)
        tok = self.proj(vec) + self.position[None, : vec.shape[1]]
        return tok, mask


class Attention(nn.Module):
    def __init__(self, d: int, heads: int, dropout: float) -> None:
        super().__init__()
        if d % heads:
            raise ValueError("d должно делиться на число голов")
        self.h = heads
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor, key_mask: Tensor, need_weights: bool = False):
        b, n, d = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        scores = q @ k.transpose(-1, -2) / math.sqrt(d // self.h)
        scores = scores.masked_fill(~key_mask[:, None, None, :], float("-inf"))
        probs = scores.softmax(-1)
        out = (self.drop(probs) @ v).transpose(1, 2).reshape(b, n, d)
        return self.out(out), (probs if need_weights else None)


class Block(nn.Module):
    def __init__(self, d: int, heads: int, attn_dropout: float, ffn_dropout: float) -> None:
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = Attention(d, heads, attn_dropout)
        hidden = int(d * 4 / 3)
        self.ffn1 = nn.Linear(d, 2 * hidden)
        self.ffn2 = nn.Linear(hidden, d)
        self.drop = nn.Dropout(ffn_dropout)

    def forward(self, x: Tensor, key_mask: Tensor, need_weights: bool = False):
        a, w = self.attn(self.n1(x), key_mask, need_weights)
        x = x + a
        u, g = self.ffn1(self.n2(x)).chunk(2, -1)
        x = x + self.ffn2(self.drop(u * F.relu(g)))
        return x, w


class RubricTransformer(nn.Module):
    def __init__(self, cardinalities: list[int], n_classes: int, buckets: int, max_words: int,
                 d: int = 64, blocks: int = 2, heads: int = 4, attn_dropout: float = 0.1,
                 ffn_dropout: float = 0.1, use_title: bool = True, use_fields: bool = True,
                 p_shift: float = 0.5, p_field: float = 0.1, gram_dropout: float = 0.2,
                 word_dropout: float = 0.1, title_mode: str = "hash", pretrained_dim: int = 312,
                 pretrained_len: int = 24) -> None:
        super().__init__()
        if title_mode not in {"hash", "pretrained"}:
            raise ValueError(title_mode)
        self.title_mode = title_mode
        self.use_title, self.use_fields = use_title, use_fields
        self.p_shift, self.p_field = p_shift, p_field
        self.num = NumericTokenizer(len(NUM_FEATURES), d)
        self.cat = CategoricalTokenizer(cardinalities, d)
        if title_mode == "hash":
            self.title = TitleEncoder(buckets, d, max_words, gram_dropout, word_dropout)
        else:
            self.title = PretrainedTitleProjector(pretrained_dim, d, pretrained_len, word_dropout)
        self.cls = nn.Parameter(torch.zeros(1, 1, d).normal_(std=1 / math.sqrt(d)))
        self.blocks = nn.ModuleList(Block(d, heads, attn_dropout, ffn_dropout) for _ in range(blocks))
        self.head = nn.Sequential(nn.LayerNorm(d), nn.ReLU(), nn.Linear(d, n_classes))
        self._shift_num = torch.tensor([c in SHIFT_FEATURES for c in NUM_FEATURES])
        self._shift_cat = torch.tensor([c in SHIFT_FEATURES for c in CAT_FEATURES])
        self.last_attention: list[Tensor] = []

    def _field_dropout(self, x_cat: Tensor, miss: Tensor) -> tuple[Tensor, Tensor]:
        if not self.training or (self.p_shift == 0 and self.p_field == 0):
            return x_cat, miss
        b = x_cat.shape[0]
        dev = x_cat.device
        shift = torch.rand(b, 1, device=dev) < self.p_shift
        cat_drop = (shift & self._shift_cat.to(dev)[None]) | (torch.rand(x_cat.shape, device=dev) < self.p_field)
        num_drop = shift & self._shift_num.to(dev)[None]
        return x_cat.masked_fill(cat_drop, MISSING), miss | num_drop

    def embed(self, x_num: Tensor, miss: Tensor, x_cat: Tensor, title: Tensor,
              title_vec: Tensor | None = None, title_mask: Tensor | None = None) -> tuple[Tensor, Tensor]:
        x_cat, miss = self._field_dropout(x_cat, miss)
        parts, masks = [], []
        b = x_num.shape[0]
        dev = x_num.device
        if self.use_fields:
            parts += [self.num(x_num, miss), self.cat(x_cat)]
            masks.append(torch.ones(b, len(NUM_FEATURES) + x_cat.shape[1], dtype=torch.bool, device=dev))
        if self.use_title:
            if self.title_mode == "hash":
                words, wmask = self.title(title)
            else:
                words, wmask = self.title(title_vec, title_mask)
            parts.append(words)
            masks.append(wmask)
        return torch.cat(parts, 1), torch.cat(masks, 1)

    def forward_tokens(self, tokens: Tensor, mask: Tensor, need_weights: bool = False) -> Tensor:
        b = tokens.shape[0]
        x = torch.cat([tokens, self.cls.expand(b, -1, -1)], 1)
        key_mask = torch.cat([mask, torch.ones(b, 1, dtype=torch.bool, device=mask.device)], 1)
        self.last_attention = []
        for blk in self.blocks:
            x, w = blk(x, key_mask, need_weights)
            if need_weights:
                self.last_attention.append(w)
        return self.head(x[:, -1])

    def forward(self, x_num, miss, x_cat, title, title_vec=None, title_mask=None,
                need_weights: bool = False) -> Tensor:
        tokens, mask = self.embed(x_num, miss, x_cat, title, title_vec, title_mask)
        return self.forward_tokens(tokens, mask, need_weights)
