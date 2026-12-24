# Прикладные задачи машинного обучения

Для каждого задания есть отдельная ветка. В README решения указаны зависимости и команды запуска.

| ДЗ | Решение | Материалы для проверки |
|---|---|---|
| 1 | [Обнаружение дронов](https://github.com/drema3-4/applied-machine-learning/blob/hw01-drone-detection/hw01_drone_detection/README.md) | [Отчёт](https://github.com/drema3-4/applied-machine-learning/blob/hw01-drone-detection/hw01_drone_detection/REPORT.md) · [Архитектура](https://github.com/drema3-4/applied-machine-learning/blob/hw01-drone-detection/hw01_drone_detection/docs/ARCHITECTURE.md) · [Метрики](https://github.com/drema3-4/applied-machine-learning/blob/hw01-drone-detection/hw01_drone_detection/results/summary.csv) |
| 2 | [Оценка ответов технической поддержки](https://github.com/drema3-4/applied-machine-learning/blob/hw02-assessor-aggregation/hw02_assessor_aggregation/README.md) | [Критерии](https://github.com/drema3-4/applied-machine-learning/blob/hw02-assessor-aggregation/hw02_assessor_aggregation/RUBRIC.md) · [Контрольные диалоги](https://github.com/drema3-4/applied-machine-learning/blob/hw02-assessor-aggregation/hw02_assessor_aggregation/CONTROL.md) · [Ноутбук](https://github.com/drema3-4/applied-machine-learning/blob/hw02-assessor-aggregation/hw02_assessor_aggregation/analysis.ipynb) |
| 3 | [Квантизация векторов](https://github.com/drema3-4/applied-machine-learning/blob/hw03-quantization/hw03_quantization/README.md) | [Ноутбук с результатами](https://github.com/drema3-4/applied-machine-learning/blob/hw03-quantization/hw03_quantization/quantization.ipynb) · [Метрики](https://github.com/drema3-4/applied-machine-learning/blob/hw03-quantization/hw03_quantization/results.csv) |
| 4 | [Разметка книги с помощью LLM](https://github.com/drema3-4/applied-machine-learning/blob/hw04-llm-ner/hw04_llm_ner/README.md) | [Отчёт](https://github.com/drema3-4/applied-machine-learning/blob/hw04-llm-ner/hw04_llm_ner/REPORT.md) · [Бенчмарк](https://github.com/drema3-4/applied-machine-learning/blob/hw04-llm-ner/hw04_llm_ner/benchmark.jsonl) · [Метрики](https://github.com/drema3-4/applied-machine-learning/blob/hw04-llm-ner/hw04_llm_ner/results/metrics.csv) |

## ДЗ №1. Обнаружение дронов

Подготовить данные для обнаружения объектов и сравнить два детектора на одной тестовой выборке. Для каждой архитектуры обучить базовую модель, проверить постепенную разморозку слоёв со снижением скорости обучения, добавить аугментации и использовать псевдометки для части обучающих изображений. Сравнить метрики, разобрать ошибки и показать примеры предсказаний.

[Результаты восьми запусков на Google Диске](https://drive.google.com/file/d/1Yl0v_JcAGpyAMPr1N0zEaxRxlA_YJQtZ/view?usp=sharing) · ZIP, 1,44 ГБ. Распакуйте архив и откройте `REPORT.html`.

## ДЗ №2. Оценка ответов технической поддержки

Подготовить сценарии диалогов, критерии оценки и контрольные примеры. Собрать независимые оценки пяти асессоров и проверить, насколько они согласны друг с другом. Сравнить голосование большинством, взвешенное голосование и метод Дауида — Скина на примерах с известным ответом. Разобрать случаи, в которых оценки расходятся.

## ДЗ №3. Квантизация векторов

Сравнить Product Quantization, Additive Quantization и Tree Quantization при одинаковом размере кода. Оценить ошибку восстановления на случайных векторах, текстовых эмбеддингах и искусственных кластерах. Провести несколько запусков на каждом наборе данных и объяснить, как структура данных влияет на выбор метода.

## ДЗ №4. Разметка датасета с помощью LLM

Выбрать задачу разметки датасета и сравнить способы повысить качество и сократить расход токенов. Проверить английский запрос, обвязки вроде Ponytail, использование лимитов в часы низкой нагрузки, выбор модели по соотношению цены и качества и автоматическую настройку промпта с помощью GEPA. Дополнительно можно исследовать другие методы.

Качество оценить на небольшом бенчмарке с ручной разметкой. Для каждого варианта измерить время, качество и расход токенов. Объяснить, какие изменения дали наибольший эффект.

## Лицензия

Код работ распространяется по [лицензии MIT](LICENSE). Условия использования сторонних данных, весов и библиотек определяют их авторы.
