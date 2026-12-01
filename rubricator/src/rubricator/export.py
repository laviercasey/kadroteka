from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.formatting.rule import FormulaRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

from .data import PLACEHOLDER, load_catalog
from .rubrics import CLASS_IDS, CLASS_TITLES

FONT = "Arial"
HEAD_FILL = PatternFill("solid", fgColor="DCE6F2")
INPUT_FILL = PatternFill("solid", fgColor="FFF2CC")
FLAG_FILL = PatternFill("solid", fgColor="F2F2F2")
THIN = Side(style="thin", color="BFBFBF")
DECISIONS = ["принять", "исправить", "отклонить"]
EXAMPLES = {
    "folk": "Сказки о животных; Сказки зарубежных писателей; Сказки русские народные",
    "prose": "Повести и рассказы советских писателей; Повести и рассказы о детях",
    "poetry": "Стихи; Стихи советских поэтов; Веселые стихи о животных",
    "history": "История; Великая Отечественная война 1941–1945 гг.; КПСС",
    "nature": "Физика; Биология; Химия",
    "geo": "География; Зарубежные страны; Страны мира",
    "culture": "Литература; Кино; Актеры театра и кино",
    "school": "Математика; Развитие речи; Русский язык",
    "tech": "Трудовое обучение; Профессии; Железнодорожный транспорт",
    "safety": "Гражданская оборона; Правила дорожного движения; Спорт",
}


def _header(ws, row: int, names: list[str], widths: list[float]) -> None:
    for j, (n, w) in enumerate(zip(names, widths), start=1):
        c = ws.cell(row=row, column=j, value=n)
        c.font = Font(name=FONT, bold=True, size=10)
        c.fill = HEAD_FILL
        c.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")
        c.border = Border(top=THIN, bottom=THIN, left=THIN, right=THIN)
        ws.column_dimensions[get_column_letter(j)].width = w
    ws.row_dimensions[row].height = 32


def _body_font(ws, first_row: int) -> None:
    for row in ws.iter_rows(min_row=first_row):
        for c in row:
            if c.font is None or not c.font.bold:
                c.font = Font(name=FONT, size=10)


def audit_rows(data_path: str) -> pd.DataFrame:
    raw = pd.read_excel(data_path, sheet_name=0, dtype=str)
    df = load_catalog(data_path)
    rows = []

    def add(i, field, value, problem, advice):
        rows.append({"ID": df.at[i, "id"], "Название": df.at[i, "title"], "Поле": field, "Значение": value,
                     "Проблема": problem, "Что сделать": advice})

    year = raw["Год"]
    num = pd.to_numeric(year, errors="coerce")
    for i in year.index[year.notna() & num.isna()]:
        add(i, "Год", year[i], "Нечисловое значение", "Указать год цифрами или оставить поле пустым")
    for i in year.index[(num < 1925) | (num > 1995)]:
        add(i, "Год", year[i], "Год вне периода выпуска диафильмов", "Проверить год по экземпляру")
    std = df.index[df["catcode_kind"] == "std"]
    yy = df.loc[std, "catcode"].str.extract(r"-(\d{2})$")[0].astype(float) + 1900
    diff = df.loc[std, "year_num"] - yy
    for i in diff.index[diff.notna() & (diff != 0)]:
        add(i, "Каткод / Год", f"{df.at[i, 'catcode']} / {int(df.at[i, 'year_num'])}",
            f"Год в каталожном коде расходится с полем «Год» на {int(abs(diff[i]))} г.",
            "Сверить с экземпляром; расхождение на 1 год обычно не ошибка")
    color = raw["Цвет"].replace(PLACEHOLDER, np.nan)
    for i in color.index[color.notna() & ~color.isin(["цв", "чб"])]:
        add(i, "Цвет", color[i], "Недопустимое значение", "Указать «цв» или «чб»")
    ft = raw["Тип кадра"]
    valid = {"рис.", "илл.", "фото", "кинокадр", "док.", "кук.", "репр.", "рис с фото"}
    for i in ft.index[ft.notna() & ~ft.isin(valid)]:
        add(i, "Тип кадра", ft[i], "Опечатка или значение из другого поля", "Исправить значение")
    frames = pd.to_numeric(raw["Кадры"].replace(PLACEHOLDER, np.nan), errors="coerce")
    for i in frames.index[frames == 0]:
        add(i, "Кадры", "0", "Нулевое число кадров", "Указать число кадров или оставить поле пустым")
    return pd.DataFrame(rows)


def build(data_path: str, results: str, out: str | None = None) -> Path:
    res = Path(results)
    sug = pd.read_csv(res / "suggestions.csv", dtype={"ID": str})
    summary = json.loads((res / "summary.json").read_text(encoding="utf-8"))
    audit = json.loads((res / "audit.json").read_text(encoding="utf-8"))
    sug = sug.sort_values(["На проверку", "Раздел 1", "Вероятность 1"], ascending=[True, True, False])
    titles = [CLASS_TITLES[c] for c in CLASS_IDS]
    wb = Workbook()

    ws = wb.active
    ws.title = "Описание"
    ws.column_dimensions["A"].width = 28
    ws.column_dimensions["B"].width = 100
    info = [
        ("Назначение", "Предложенные тематические разделы для записей каталога диафильмов без предметной рубрики. "
                       "Разделы предложены нейросетевым рубрикатором (ансамбль трансформера и логистической "
                       "регрессии). Решение о рубрике принимает библиограф."),
        ("Порядок проверки", "1) начать с записей, у которых в столбце «На проверку» стоит «нет»: для них предложение "
                             "уверенное; 2) в столбце «Решение библиографа» выбрать «принять», «исправить» или "
                             "«отклонить»; 3) при исправлении выбрать верный раздел в столбце «Раздел по решению "
                             "библиографа»; 4) записи с отметкой «да» проверять обязательно."),
        ("Столбцы для заполнения", "Выделены жёлтым: «Решение библиографа», «Раздел по решению библиографа», "
                                   "«Комментарий». Остальные столбцы заполнены программой."),
        ("Пример заполнения", "Решение библиографа: исправить; Раздел по решению библиографа: Художественная проза; "
                              "Комментарий: рассказ, а не сказка."),
        ("Вероятность 1", "Среднее двух оценок вероятности первого раздела, полученных от нейросети после "
                          "температурной калибровки и от логистической регрессии."),
        ("Разброс MC Dropout", "Стандартное отклонение вероятности первого раздела у нейросетевого компонента "
                               "за 20 проходов со случайным отключением части нейронов."),
        ("На проверку", "«да», если разброс не меньше 0,10 или вероятность первого раздела меньше 0,5."),
        ("Разделы выше порога", "Все разделы, вероятность которых выше порога, подобранного для раздела "
                                "на валидационной выборке (до трёх)."),
        ("Ключевые признаки", "Поля записи и слова названия с наибольшим положительным вкладом в оценку "
                              "нейросети для первого раздела ансамбля (интегрированные градиенты)."),
        ("Разделы по копии", "Разделы размеченной записи того же диафильма (копия, переиздание или другая часть), "
                             "если она есть в каталоге."),
        ("Лист «Сводка»", "Число предложений по разделам и ход проверки; считается формулами и обновляется "
                          "при заполнении решений."),
        ("Лист «Аудит»", "Записи с ошибками, найденными при аудите выгрузки: год, каталожный код, цвет, тип кадра, "
                         "число кадров."),
        ("Качество на тестовой выборке", "macro-AP {:.3f}, micro-F1 {:.3f}, точность первого раздела {:.3f} "
                                         "(тестовые записи с пропусками, как у записей без рубрики).".format(
                                             summary["results"]["Ансамбль: трансформер + ЛР"]["shifted"]["macro_ap"],
                                             summary["results"]["Ансамбль: трансформер + ЛР"]["shifted"]["micro_f1"],
                                             summary["results"]["Ансамбль: трансформер + ЛР"]["shifted"]["p_at_1"])),
        ("Источник", "Выгрузка каталога диафильмов РГДБ; программа rubricator, команда "
                     "python -m rubricator.pipeline."),
    ]
    ws.cell(row=1, column=1, value="Предложенные разделы для записей без рубрики").font = Font(name=FONT, bold=True, size=13)
    for i, (k, v) in enumerate(info, start=3):
        a, b = ws.cell(row=i, column=1, value=k), ws.cell(row=i, column=2, value=v)
        a.font, b.font = Font(name=FONT, bold=True, size=10), Font(name=FONT, size=10)
        a.alignment = Alignment(vertical="top", wrap_text=True)
        b.alignment = Alignment(vertical="top", wrap_text=True)
    ws.cell(row=6, column=2).fill = INPUT_FILL

    ws = wb.create_sheet("Предложения")
    cols = list(sug.columns) + ["Решение библиографа", "Раздел по решению библиографа", "Комментарий"]
    widths = [22, 44, 24, 7, 30, 11, 30, 11, 40, 11, 10, 36, 30, 16, 30, 30]
    _header(ws, 1, cols, widths)
    for r, rec in enumerate(sug.itertuples(index=False), start=2):
        for j, v in enumerate(rec, start=1):
            if isinstance(v, float) and np.isnan(v):
                v = None
            c = ws.cell(row=r, column=j, value=v)
            if cols[j - 1] in ("Вероятность 1", "Вероятность 2", "Разброс MC Dropout"):
                c.number_format = "0.000"
        for j in range(len(sug.columns) + 1, len(cols) + 1):
            ws.cell(row=r, column=j).fill = INPUT_FILL
    last = len(sug) + 1
    dec_col = get_column_letter(len(sug.columns) + 1)
    sec_col = get_column_letter(len(sug.columns) + 2)
    flag_col = get_column_letter(cols.index("На проверку") + 1)
    dv1 = DataValidation(type="list", formula1='"' + ",".join(DECISIONS) + '"', allow_blank=True)
    dv2 = DataValidation(type="list", formula1=f"=Разделы!$A$2:$A${len(titles) + 1}", allow_blank=True)
    ws.add_data_validation(dv1)
    ws.add_data_validation(dv2)
    dv1.add(f"{dec_col}2:{dec_col}{last}")
    dv2.add(f"{sec_col}2:{sec_col}{last}")
    ws.conditional_formatting.add(f"A2:{get_column_letter(len(sug.columns))}{last}",
                                  FormulaRule(formula=[f'${flag_col}2="да"'], fill=FLAG_FILL))
    ws.freeze_panes = "C2"
    ws.auto_filter.ref = f"A1:{get_column_letter(len(cols))}{last}"
    _body_font(ws, 2)

    ws = wb.create_sheet("Сводка", 1)
    heads = ["Раздел", "Предложен первым", "Уверенных", "На проверку", "Проверено", "Принято",
             "Доля принятых среди проверенных"]
    _header(ws, 1, heads, [40, 14, 12, 12, 12, 11, 18])
    rng = lambda col: f"Предложения!${col}$2:${col}${last}"
    sec1 = get_column_letter(cols.index("Раздел 1") + 1)
    for i, t in enumerate(titles, start=2):
        ws.cell(row=i, column=1, value=t)
        ws.cell(row=i, column=2, value=f"=COUNTIF({rng(sec1)},A{i})")
        ws.cell(row=i, column=3, value=f'=COUNTIFS({rng(sec1)},A{i},{rng(flag_col)},"нет")')
        ws.cell(row=i, column=4, value=f'=COUNTIFS({rng(sec1)},A{i},{rng(flag_col)},"да")')
        ws.cell(row=i, column=5, value=f'=COUNTIFS({rng(sec1)},A{i},{rng(dec_col)},"<>")')
        ws.cell(row=i, column=6, value=f'=COUNTIFS({rng(sec1)},A{i},{rng(dec_col)},"принять")')
        ws.cell(row=i, column=7, value=f'=IFERROR(F{i}/E{i},"—")').number_format = "0.0%"
    tot = len(titles) + 2
    ws.cell(row=tot, column=1, value="Всего").font = Font(name=FONT, bold=True, size=10)
    for j in range(2, 7):
        L = get_column_letter(j)
        ws.cell(row=tot, column=j, value=f"=SUM({L}2:{L}{tot - 1})").font = Font(name=FONT, bold=True, size=10)
    ws.cell(row=tot, column=7, value=f'=IFERROR(F{tot}/E{tot},"—")').number_format = "0.0%"
    ws.cell(row=tot + 2, column=1, value="Записей в таблице")
    ws.cell(row=tot + 2, column=2, value=f"=COUNTA(Предложения!$A$2:$A${last})")
    ws.cell(row=tot + 3, column=1, value="Доля записей на проверку")
    ws.cell(row=tot + 3, column=2, value=f"=D{tot}/B{tot + 2}").number_format = "0.0%"
    ws.cell(row=tot + 4, column=1, value="Решений «исправить»")
    ws.cell(row=tot + 4, column=2, value=f'=COUNTIF({rng(dec_col)},"исправить")')
    _body_font(ws, 2)

    ws = wb.create_sheet("Разделы")
    _header(ws, 1, ["Раздел", "Записей с разделом среди размеченных", "Самые частые исходные рубрики"], [40, 16, 80])
    for i, c in enumerate(CLASS_IDS, start=2):
        ws.cell(row=i, column=1, value=CLASS_TITLES[c])
        ws.cell(row=i, column=2, value=audit["class_counts"][c])
        ws.cell(row=i, column=3, value=EXAMPLES[c])
    n = len(CLASS_IDS) + 3
    ws.cell(row=n, column=1, value="Источник: audit.json, поле class_counts; разделы составлены по частоте рубрик "
                                   "и требуют согласования с библиографами.")
    _body_font(ws, 2)

    ws = wb.create_sheet("Аудит")
    a = audit_rows(data_path)
    _header(ws, 1, list(a.columns), [22, 44, 14, 22, 44, 44])
    for r, rec in enumerate(a.itertuples(index=False), start=2):
        for j, v in enumerate(rec, start=1):
            ws.cell(row=r, column=j, value=v)
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:F{len(a) + 1}"
    _body_font(ws, 2)

    path = Path(out) if out else res / "rubricator_suggestions.xlsx"
    wb.save(path)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/diafilm.xlsx")
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    print(build(a.data, a.results, a.out))


if __name__ == "__main__":
    main()
