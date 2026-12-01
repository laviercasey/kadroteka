# Рубрикатор диафильмов

Пакет сопоставляет предметные рубрики с десятью тематическими разделами. Для записей без рубрик он объединяет прогнозы трансформера и логистической регрессии по TF-IDF. В результатах сохраняются предложенные разделы, вероятности, признаки, повлиявшие на прогноз, и отметка для первоочередной проверки.

## Установка и тесты

Команды выполняются из папки `rubricator`. Проверенная версия Python — 3.12.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install --no-deps -e .
.\.venv\Scripts\python.exe -m pytest
```

На Linux и macOS путь к интерпретатору — `.venv/bin/python`. Для тестов используются искусственные записи, сеть и веса модели не требуются. Дополнительная проверка исходной выгрузки запускается, если в переменной окружения `RUBRICATOR_REFERENCE_XLSX` задан путь к ней.

## Подготовка данных и обучение

Сохраните совместимую книгу Excel в `data/diafilm.xlsx`. Для обучения нужны размеченные примеры тематических разделов и записи без рубрики. Первый лист содержит каталог. Имена полей, включая «Название», «Рубрика», «Год» и «ID», заданы в [data.py](src/rubricator/data.py). Для аудита используются также поля «ГФФ» и «Дата ввода записи». Лист «Нормализация» задаёт связи между частями издания столбцами `ID-diafilm`, `previous`, `next` и «Метод». Копии и связанные части попадают в одну группу при разделении на выборки.

```powershell
.\.venv\Scripts\python.exe -m rubricator.pipeline --data data/diafilm.xlsx --out results
.\.venv\Scripts\python.exe -m rubricator.export --data data/diafilm.xlsx --results results
```

При первом обучении загружается модель `cointegrated/rubert-tiny2`. Векторы названий кэшируются в `data/cache`. Оценки моделей сохраняются в `results/summary.json`, предложения — в `results/suggestions.csv`, книга для проверки — в `results/rubricator_suggestions.xlsx`. CSV можно передать в [Кадротеку](../web/README.md).
