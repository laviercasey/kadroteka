import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from rubricator.data import assign_groups, catcode_kind, load_catalog, parse_year, title_base
from rubricator.evaluate import ece_binary, multilabel_metrics
from rubricator.features import SHIFT_FEATURES, FeatureEncoder, mask_like_unlabeled, missing_patterns, word_ngrams
from rubricator.interpret import integrated_gradients
from rubricator.model import RubricTransformer
from rubricator.rubrics import CLASS_IDS, classes_for_head, classes_for_record, split_rubrics
from rubricator.text_embed import merge_pieces
from rubricator.train import TemperatureScaler, f1_thresholds, macro_ap

@pytest.mark.parametrize("head,expected", [
    ("Сказки о животных", {"folk"}),
    ("Английские народные сказки", {"folk"}),
    ("Повести и рассказы советских писателей", {"prose"}),
    ("Рассказы о Ленине", {"prose", "history"}),
    ("Веселые стихи о животных", {"poetry"}),
    ("Гражданская оборона", {"safety"}),
    ("Правила дорожного движения", {"safety"}),
    ("Математика", {"school"}),
    ("Физика", {"nature"}),
    ("Кино в СССР", {"culture"}),
    ("Дошкольники", set()),
])
def test_rubric_mapping(head, expected):
    assert classes_for_head(head) == expected


def test_record_classes_ignore_fragments():
    value = "Стихи; - 10 кл.; Гражданская оборона - Учебники;"
    assert split_rubrics(value)[1] == "- 10 кл."
    assert classes_for_record(value) == {"poetry", "safety"}


def test_parse_year_variants():
    assert parse_year("1978") == 1978
    assert parse_year("[1945]") == 1945
    assert parse_year("19771977") == 1977
    assert np.isnan(parse_year("193#"))
    assert np.isnan(parse_year("2023"))


def test_title_base_removes_parts():
    assert title_base("Соловей.Часть первая. в двух частях") == title_base("Соловей")
    assert title_base("Дети и огонь. Ч. 1") == "дети и огонь"


def test_catcode_kind():
    assert catcode_kind("Д-258-78") == "std"
    assert catcode_kind("1298") == "digits"
    assert catcode_kind("Д-226 26.VIII. 75") == "dated"
    assert catcode_kind("Г-хххх") == "other"
    assert catcode_kind(np.nan) == "none"


def test_groups_join_copies_and_links():
    df = pd.DataFrame({"id": ["a", "b", "c", "d"], "author_norm": ["x", "x", "y", "z"],
                       "title_base": ["соловей", "соловей", "другое", "третье"]})
    links = pd.DataFrame({"id": ["c"], "previous": [None], "next": ["d"]})
    g = assign_groups(df, links)
    assert g[0] == g[1] and g[2] == g[3] and g[0] != g[2]


@pytest.fixture(scope="module")
def catalog(tmp_path_factory):
    rows = []
    for i in range(12):
        marked = i < 8
        rows.append({
            "ID": f"TEST-{i}", "Название": f"Учебный диафильм {i}", "Автор": "Учебная студия",
            "Год": str(1980 + i), "Студия": "Студия", "Рубрика": "Физика" if marked else None,
            "Цвет": "цв" if marked else "нет значения", "Тип кадра": "рис." if marked else None,
            "Кадры": 36 if marked else None, "Каткод": "Д-100-80" if marked else None,
            "Шифр": "12-3" if marked else None, "Происхождение экземпляра": None,
        })
    path = tmp_path_factory.mktemp("catalog") / "catalog.xlsx"
    pd.DataFrame(rows).to_excel(path, index=False)
    return load_catalog(path)


def test_catalog_loads(catalog):
    assert len(catalog) == 12 and catalog["id"].is_unique
    assert catalog["labeled"].sum() == 8
    assert catalog.loc[~catalog["labeled"], "color"].isna().all()
    assert not (catalog == "нет значения").any().any()


@pytest.mark.skipif(not os.environ.get("RUBRICATOR_REFERENCE_XLSX"), reason="Требуется исходная выгрузка РГДБ")
def test_reference_catalog():
    catalog = load_catalog(Path(os.environ["RUBRICATOR_REFERENCE_XLSX"]))
    assert len(catalog) == 15347 and catalog["id"].is_unique
    assert catalog["labeled"].sum() == 7873
    assert not (catalog == "нет значения").any().any()


def test_word_ngrams_contains_word():
    g = word_ngrams("кот")
    assert "<кот>" in g and "<ко" in g and "от>" in g


def test_encoder_shapes_and_missing(catalog):
    sub = catalog.head(200)
    enc = FeatureEncoder(min_count=1).fit(sub)
    e = enc.transform(sub, [f"y_{c}" for c in CLASS_IDS])
    assert e.x_num.shape == (len(sub), 2) and e.x_cat.shape == (len(sub), 6)
    assert e.title.shape == (len(sub), enc.max_words, enc.max_grams)
    assert e.y.shape == (len(sub), len(CLASS_IDS))


def test_mask_like_unlabeled_copies_patterns(catalog):
    unl = catalog[~catalog["labeled"]]
    lab = catalog[catalog["labeled"]].head(500)
    pat = missing_patterns(unl)
    masked = mask_like_unlabeled(lab, pat, seed=0)
    assert missing_patterns(masked).mean() > missing_patterns(lab).mean()
    assert set(SHIFT_FEATURES) <= set(masked.columns)


def _batch(n=8, L=16, G=24, card=(5, 7, 4, 4, 5, 6), mode="hash"):
    torch.manual_seed(0)
    x_num = torch.randn(n, 2)
    miss = torch.zeros(n, 2, dtype=torch.bool)
    miss[0, 1] = True
    x_cat = torch.stack([torch.randint(0, c, (n,)) for c in card], 1)
    title = torch.randint(0, 50, (n, L, G))
    title[:, 10:] = 0
    tv = torch.randn(n, 24, 312)
    tm = torch.zeros(n, 24, dtype=torch.bool)
    tm[:, :5] = True
    return x_num, miss, x_cat, title, tv, tm


@pytest.mark.parametrize("mode", ["hash", "pretrained"])
def test_model_forward_and_grad(mode):
    b = _batch()
    m = RubricTransformer([5, 7, 4, 4, 5, 6], 10, buckets=64, max_words=16, d=32, heads=4, title_mode=mode)
    out = m(*b)
    assert out.shape == (8, 10)
    out.sum().backward()
    used = [p for n, p in m.named_parameters() if p.grad is not None]
    assert len(used) > 10


def test_padding_does_not_change_prediction():
    m = RubricTransformer([5, 7, 4, 4, 5, 6], 10, buckets=64, max_words=16, d=32, heads=4,
                          title_mode="pretrained").eval()
    b = list(_batch())
    a = m(*b)
    b[4] = b[4].clone()
    b[4][:, 10:] = 123.0
    torch.testing.assert_close(a, m(*b))


def test_field_dropout_only_in_training():
    m = RubricTransformer([5, 7, 4, 4, 5, 6], 10, buckets=64, max_words=16, d=32, heads=4, p_shift=1.0)
    x_cat = torch.full((4, 6), 3)
    miss = torch.zeros(4, 2, dtype=torch.bool)
    m.train()
    xc, mi = m._field_dropout(x_cat, miss)
    assert (xc[:, 2:] == 1).all() and mi[:, 1].all()
    m.eval()
    xc, mi = m._field_dropout(x_cat, miss)
    assert (xc == 3).all() and not mi.any()


def test_integrated_gradients_completeness():
    from rubricator.features import Encoded
    b = _batch()
    e = Encoded(*(t.numpy() for t in b[:4]), None, b[4].numpy(), b[5].numpy())
    m = RubricTransformer([5, 7, 4, 4, 5, 6], 10, buckets=64, max_words=16, d=32, heads=4,
                          title_mode="pretrained").eval()
    attr, delta = integrated_gradients(m, e, np.zeros(8, dtype=int), steps=128)
    assert attr.shape[0] == 8 and np.abs(delta).max() < 1e-2


def test_merge_pieces():
    assert merge_pieces(["Бал", "##де", "и"], np.array([0.5, 0.25, 0.1])) == [("Балде", 0.75), ("и", 0.1)]


def test_temperature_recovers_overconfidence():
    rng = np.random.default_rng(0)
    z = rng.normal(0, 2, (5000, 2))
    y = (rng.random((5000, 2)) < 1 / (1 + np.exp(-z))).astype(float)
    ts = TemperatureScaler().fit((z * 3).astype(np.float32), y.astype(np.float32))
    assert np.allclose(ts.t, 3, atol=0.3)


def test_metrics_perfect_and_thresholds():
    y = np.array([[1, 0], [0, 1], [1, 1], [0, 0]], dtype=float)
    p = y * 0.9 + 0.05
    th = f1_thresholds(y, p)
    m = multilabel_metrics(y, p, th)
    assert m["micro_f1"] == 1.0 and m["macro_ap"] == 1.0 and macro_ap(y, p) == 1.0
    assert ece_binary(np.array([0, 1] * 50), np.array([0.5] * 100)) < 1e-9


def test_top_tokens_skip_punctuation():
    from rubricator.interpret import top_tokens
    pairs = [("«.»", 5.0), ("«в»", 4.0), ("«Ч»", 3.0), ("«для»", 2.5), ("«Сказка»", 2.0), ("автор", 1.0),
             ("«1869»", 0.5), ("год", -1.0)]
    assert top_tokens(pairs, k=3) == [("«Сказка»", 2.0), ("автор", 1.0), ("«1869»", 0.5)]


def test_leading_attributions_include_records_without_positive_tokens():
    from rubricator.interpret import leading_attribution_shares, top_tokens

    rankings = [
        top_tokens([("«год»", 1.0)]),
        top_tokens([("студия", 1.0)]),
        top_tokens([("автор", -1.0), ("«и»", 1.0)]),
    ]
    shares = leading_attribution_shares(rankings)
    assert shares["share_title_word_in_top1"] == 1 / 3
    assert shares["share_without_positive_token"] == 1 / 3
