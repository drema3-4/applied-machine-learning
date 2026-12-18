# ДЗ №1. Обнаружение дронов на DUT Anti-UAV

Как меняется качество детектора, если открывать слои постепенно, отражать изображения и добавлять псевдометки? Для YOLO11n и Faster R-CNN MobileNetV3 Large FPN проведено по четыре независимых запуска. Лучший результат на test у YOLO11n с разморозкой и отражениями — 56,45% mAP50–95.

| YOLO11n | Faster R-CNN | Условия |
|---|---|---|
| 01 | 05 | Все группы открыты с начала, LR равен 0,001 |
| 02 | 06 | Разморозка в четыре этапа со снижением LR |
| 03 | 07 | То же обучение со случайным горизонтальным отражением |
| 04 | 08 | Те же преобразования и один кадр с псевдометками в каждом из последних 1 300 батчей |

[Устройство эксперимента](docs/index.md) · [Очистка и разбиение данных](docs/data.md) · [Параметры](config.toml)

## Результаты серии hw1

[Аналитический отчёт](REPORT.md) · [Все метрики](results/summary.csv) · [Динамика на val](results/validation.csv) · [Аудит псевдометок](results/teachers.csv) · [Размеры целей](results/sizes.csv)

Откройте `REPORT.html` из архива работы в браузере. В него встроены три графика и шесть пар предсказаний на одинаковых кадрах. Для просмотра не нужны интернет и Python. [Координаты рамок](results/examples.json) доступны отдельно. Архивы DUT, веса и журналы обучения в комплект не входят.

## Быстрая проверка без GPU и DUT

Работайте из каталога с `main.py` на Windows или Linux x86-64. Выберите один из двух способов установки. Версия Python для экспериментов — 3.12.12.

**С [uv](https://docs.astral.sh/uv/)**

```sh
uv sync --locked
uv run --locked python main.py check-report
uv run --locked python -m scripts.figures
```

**С pip** создайте окружение командой `python -m venv .venv` с Python 3.12. Активируйте его через `.\.venv\Scripts\Activate.ps1` в PowerShell или `source .venv/bin/activate` в Linux.

```sh
python -m pip install -r requirements.txt
python -m pip check
python main.py check-report
python -m scripts.figures
```

- `check-report` рассчитывает метрики на искусственных рамках для восьми запусков. В напечатанном каталоге `runs/check-report-…/` появятся `report.md`, `summary.csv` и два PNG. Эти числа нужны только для проверки вычислений.
- `scripts.figures` строит три SVG по **реальным** таблицам из `results/`. Данные об обучении и предсказания при этом не меняются.

Оба набора зависимостей экспортированы из `uv.lock`. В [requirements.txt](requirements.txt) входят библиотеки для анализа, подготовки DUT, тестов и документации. Если используете pip для обучения, установите [полный набор](requirements-train.txt) командой ниже. В остальных командах вместо `uv run --locked --group train python` используйте `python` в активированном окружении и пропустите `uv sync`.

```sh
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 -r requirements-train.txt
```

## Запуск на DUT

Возьмите `train.zip`, `val.zip` и `test.zip` из раздела Detection [DUT Anti-UAV](https://github.com/wangdongdut/DUT-Anti-UAV). Положите их в `data/raw/` без распаковки. Для другого каталога добавьте к команде подготовки `--source "путь к архивам"`. Подготовка сверяет SHA-256 исходных ZIP, поэтому заново упакованные файлы не подойдут.

```sh
uv sync --locked --group train
uv run --locked --group train python main.py prepare
uv run --locked --group train python main.py smoke
```

После очистки должно остаться 9 452 кадра. При seed 42 текущая версия данных `663d24d29331e3dd` совпадает с серверной `cddacb8ba19b879a` по всем пяти манифестам и `audit.csv`. Идентификатор учитывает текст модуля подготовки.

При первом запуске моделей скачиваются веса COCO в `weights/`. Профиль `smoke` обучает восемь конфигураций на небольшой выборке. В `runs/smoke-…/summary.csv` ожидаются восемь строк `complete` с оценкой на val. Скрытые ответы и test в этой проверке не используются.

## Полная серия

Серия `hw1` выполнялась на Ubuntu с RTX 2080 Ti. Нужна NVIDIA GPU с драйвером для CUDA 12.8. На Debian или Ubuntu x86-64 с архивами в `data/raw/` можно установить окружение и начать новую серию одной командой. При первой установке скрипт проверяет наличие 20 ГиБ свободного места. Для недостающих системных пакетов нужны права root или sudo без пароля.

```sh
bash scripts/debian.sh --series hw1
```

В готовом окружении используйте прямой запуск. Первая команда проверяет данные и CUDA, выполняет 3 шага прогрева и 10 измеряемых шагов на каждой модели. Замеры сохраняются в `runs/benchmark-…/benchmark.json`. Вторая команда запускает обучение. Выберите свободное имя серии и запускайте её только одним способом.

```sh
uv run --locked --group train python main.py run --profile full --series hw1 --check-only
uv run --locked --group train python main.py run --profile full --series hw1
```

Для продолжения прерванной серии используйте `uv run --locked --group train python main.py resume --series hw1`. Нужны та же версия кода, исходные данные и веса. Контрольные точки исходной серверной серии привязаны к версии кода, с которой она запускалась.

В `runs/hw1/` появятся `report.md`, `summary.csv`, графики `comparison.png` и `learning.png`. Каталоги `01`–`08` содержат журналы, `best.pt`, `last.pt` и метрики. Контрольные суммы записаны в `SHA256SUMS`.

## Проверка кода и документация

```sh
uv run --locked --group train python -m pytest -q -W error
uv run --locked --group train python -m mkdocs build --strict
```

Две проверки адаптеров используют локальные веса COCO и пропускаются, если они ещё не загружены. Для базовой проверки уберите `--group train` из обеих команд. Тогда тесты, зависящие от PyTorch, будут пропущены. Справка по модулям появится в `site/index.html`.

## Сборка отчёта с примерами

Подготовьте DUT и замените `<version>` на путь, который напечатала команда `prepare`. Для галереи нужны исходные кадры и сохранённые координаты. Веса и GPU не требуются. Если установлено только базовое окружение, уберите `--group train` из команд.

```sh
uv run --locked --group train python -m scripts.gallery --version "<version>"
uv run --locked --group train python -m scripts.offline
```

## Проверка результатов по снимкам

Для повторного расчёта нужны полная серия со снимками и журналами, соответствующая версия DUT и исходные веса COCO. Здесь `<weights>` — каталог `weights/`, а `<series>` — путь к каталогу, где лежат `frozen.json` и `SHA256SUMS`. Для воспроизведения исходного отчёта используйте архив серии `hw1`. При повторном запуске команды обновляют таблицы в `results/`, поэтому для другой серии используйте отдельную копию.

```sh
uv run --locked --group train python -m scripts.export_results "<series>"
uv run --locked --group train python -m scripts.predict_test --series "<series>" --version "<version>" --weights "<weights>"
uv run --locked --group train python -m scripts.paired --version "<version>"
uv run --locked --group train python -m scripts.figures
```

Первая команда проверяет SHA-256 и извлекает результаты восьми запусков. Вторая выполняет только предсказания для 03, 05 и 06. Третья сопоставляет обнаружения на одинаковых кадрах и обновляет примеры. [Локальные счётчики](results/local_counts.csv) хранятся отдельно от серверных метрик. Для обновления галереи и HTML повторите две команды из раздела «Сборка отчёта с примерами».
