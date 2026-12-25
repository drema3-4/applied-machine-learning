# ДЗ №2. Как объединить десять оценок одного текста

[Отчёт и график](REPORT.md) · [Итоговые метрики](results/metrics.csv) · [Ответы по заданиям](results/predictions.csv)

Взял 8 000 оценок из эксперимента Snow и соавторов. Участники определяли, следует ли короткая гипотеза из текста. На каждой из 800 пар сравнил Majority Vote, Weighted Majority Vote и Dawid–Skene с независимым эталоном RTE-1. При десяти голосах лучшую точность показал Dawid–Skene (93%). На случайных подвыборках из трёх голосов лучше сработало простое большинство.

## Запуск

Выполните команды из каталога `hw02_assessor_aggregation` в ветке `hw02-assessor-aggregation`. Проверено на Python 3.14. Для установки зависимостей используйте виртуальное окружение.

```bash
python -m pip install -r requirements.txt
python -W error -m unittest -v
python -W error experiment.py
python -W error plot.py
```

Данные уже лежат в `data/`. После установки библиотек интернет не нужен. Тесты проверяют в том числе 65 ничьих в исходной разметке. Скрипт эксперимента заново создаёт CSV в `results/`, а последний скрипт строит [график](results/comparison.svg). Для самопроверки в выводе должны быть такие строки.

```text
Dawid-Skene converged in 35 iterations
MV: expected accuracy 0.896875, accuracy 0.88875, macro-F1 0.88848
WMV: expected accuracy 0.922500, accuracy 0.92250, macro-F1 0.92248
DS: expected accuracy 0.930000, accuracy 0.93000, macro-F1 0.92997
```

В первом столбце точности каждый спор 5:5 даёт большинству в среднем полбалла. Во втором столбце и при расчёте macro-F1 используется один розыгрыш с seed 42. Все методы получают одинаковые случайные биты при ничьих.

## Данные

- [votes.csv](data/votes.csv) содержит номер пары `task`, заменённый порядковым номером идентификатор участника `worker` и его ответ `label`. Единица означает, что гипотеза следует из текста.
- [items.csv](data/items.csv) содержит номер пары, номер исходного пакета из 20 заданий `batch`, эталон `gold` и категорию `category` из RTE. Номер пары совпадает с `orig_id` в таблице голосов и `id` в корпусе. Категорию в моделях не использовал.

Чтобы заново собрать таблицы из первоисточников, запустите `python -W error prepare.py` с доступом к сети. Этот шаг необязателен. Скрипт загружает [голоса](https://raw.githubusercontent.com/copenlu/aggregating-crowd-annotations-ood/eecaa50a32e11f205f40a0961b5f286e3e33f110/data/RTE/rte.standardized.tsv) и [пары с эталонами](https://raw.githubusercontent.com/copenlu/aggregating-crowd-annotations-ood/eecaa50a32e11f205f40a0961b5f286e3e33f110/data/RTE/rte1.tsv) из зафиксированной версии [репозитория CopeNLU](https://github.com/copenlu/aggregating-crowd-annotations-ood/tree/eecaa50a32e11f205f40a0961b5f286e3e33f110/data/RTE), проверяет SHA-256, уникальность голосов и совпадение эталонов. Исходные TSV остаются в локальном кэше `.cache/`.

## Как устроен эксперимент

- [aggregation.py](aggregation.py) реализует три алгоритма на NumPy. Основному сравнению доступны только номера участников и их ответы. Отдельная функция для контрольных примеров принимает эталоны лишь выбранных пар.
- [experiment.py](experiment.py) считает статистики, агрегирует ответы, проверяет качество и повторяет эксперимент при меньшем числе голосов. В начале файла заданы число повторов и seed.
- [test_aggregation.py](test_aggregation.py) проверяет расчёты на небольших примерах и структуру корпуса. [plot.py](plot.py) строит график из сохранённых результатов.

| Что проверить | Таблицы |
|---|---|
| Состав выборки и согласие | [Статистики](results/statistics.csv) · [Нагрузка и ответы участников](results/workers.csv) |
| Ошибки и разногласия | [Ответы по парам](results/predictions.csv) · [Разбиение по перевесу голосов](results/agreement.csv) |
| Сравнение методов | [Метрики и матрицы ошибок](results/metrics.csv) · [Парные разности точности](results/differences.csv) |
| Влияние числа оценок | [120 запусков](results/overlap.csv) |
| Калибровка весов | [160 контролей](results/controls.csv) · [Сравнение на остальных 640 парах](results/calibration.csv) |

## Источники

1. I. Dagan, O. Glickman, B. Magnini. *The PASCAL Recognising Textual Entailment Challenge*, 2005. [Описание корпуса RTE-1](https://github.com/copenlu/aggregating-crowd-annotations-ood/blob/eecaa50a32e11f205f40a0961b5f286e3e33f110/data/RTE/README).
2. R. Snow, B. O’Connor, D. Jurafsky, A. Y. Ng. [Cheap and Fast — But is it Good? Evaluating Non-Expert Annotations for Natural Language Tasks](https://aclanthology.org/D08-1027/), EMNLP 2008, раздел 4.3.
3. A. P. Dawid, A. M. Skene. [Maximum Likelihood Estimation of Observer Error-Rates Using the EM Algorithm](https://doi.org/10.2307/2346806), 1979.

Лицензия MIT репозитория относится к коду. Условия использования исходных данных определяют их авторы.
