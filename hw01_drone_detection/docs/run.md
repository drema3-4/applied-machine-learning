# Запуск и проверка

Все команды выполняются из папки `hw01_drone_detection` с файлом `main.py`. Проект рассчитан на Windows и Linux x86-64 с Python 3.12.12.

## Проверка без GPU

```sh
uv sync --locked
uv run --locked python main.py check-report
uv run --locked python -m scripts.figures
```

В `runs/check-report-…/` появятся `report.md`, `summary.csv` и два PNG с демонстрационными данными. Последняя команда отдельно строит графики по таблицам реальной серии из `results/`.

## Установка через pip

Если используете pip, создайте окружение командой `python -m venv .venv`. В PowerShell активируйте его через `.\.venv\Scripts\Activate.ps1`, в Linux через `source .venv/bin/activate`.

```sh
python -m pip install -r requirements.txt
python -m pip check
python main.py check-report
python -m scripts.figures
```

Для обучения нужен полный набор зависимостей.

```sh
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 -r requirements-train.txt
```

Оба списка зависимостей получены из `uv.lock`. В активном окружении pip пропускайте `uv sync` и заменяйте `uv run --locked --group train python` на `python`.

## Короткая серия на DUT

Положите исходные архивы из раздела Detection [DUT Anti-UAV](https://github.com/wangdongdut/DUT-Anti-UAV) в `data/raw/`. Имена файлов должны быть `train.zip`, `val.zip` и `test.zip`. Если они лежат в другой папке, добавьте к `prepare` параметр `--source "путь к архивам"`.

```sh
uv sync --locked --group train
uv run --locked --group train python main.py prepare
uv run --locked --group train python main.py smoke
```

Сохраните путь к версии данных, который напечатает `prepare`. При первом запуске моделей программа загрузит веса COCO в `weights/`. В `runs/smoke-…/summary.csv` должно быть восемь строк со статусом `complete` и выборкой `val`. Короткая серия не читает test и скрытые ответы.

Если группа `train` уже установлена, указывайте `--group train` и при запуске других команд через uv, чтобы сохранить обучающие библиотеки в окружении.

## Полная серия

Нужна видеокарта NVIDIA с драйвером для CUDA 12.8. На Debian или Ubuntu с архивами в `data/raw/` можно установить зависимости и запустить серию одной командой.

```sh
bash scripts/debian.sh --series hw1
```

При первой установке скрипт проверит наличие 20 ГиБ свободного места. Для установки недостающих системных пакетов нужны права root или sudo без пароля.

Если окружение уже готово, используйте прямой запуск. Первая команда проверит данные и CUDA. Каждая модель выполнит три шага прогрева и десять шагов для замера скорости. Результат появится в `runs/benchmark-…/benchmark.json`. Вторая команда начнёт серию. Используйте свободное имя, чтобы сохранить предыдущие результаты.

```sh
uv run --locked --group train python main.py run --profile full --series hw1 --check-only
uv run --locked --group train python main.py run --profile full --series hw1
```

Для продолжения прерванного запуска нужны та же версия кода, данные и начальные веса. Снимки исходной серверной серии привязаны к версии кода, на которой она обучалась.

```sh
uv run --locked --group train python main.py resume --series hw1
```

## Проверка кода и сборка сайта

```sh
uv run --locked --group train python -m pytest -q -W error
uv run --locked --group train python -m mkdocs build --strict
uv run --locked --group train python -m mkdocs serve
```

Откройте [локальный сайт](http://127.0.0.1:8000/). Для остановки нажмите Ctrl+C. Готовый сайт из `site/` можно посмотреть отдельно командой `python -m http.server 8000 --bind 127.0.0.1 --directory site` по тому же адресу.

Для базового окружения уберите `--group train`. Проверки с PyTorch будут пропущены. Два теста адаптеров также требуют локальных весов COCO.

## Отчёт с примерами

Чтобы собрать `REPORT.html`, подставьте вместо `<version>` путь, который напечатала команда `prepare`. Галерея использует исходные кадры DUT и сохранённые рамки из `results/examples.json`. С базовым окружением уберите `--group train`.

```sh
uv run --locked --group train python -m scripts.gallery --version "<version>"
uv run --locked --group train python -m scripts.offline
```

## Повторный расчёт по снимкам

Эти команды нужны для проверки предсказаний по весам моделей. В архиве работы есть готовые таблицы. Для повторного расчёта потребуется полная серия со снимками и журналами. Подставьте вместо `<series>` каталог с `frozen.json` и `SHA256SUMS`, вместо `<weights>` укажите каталог начальных весов COCO. Для другой серии используйте копию проекта, поскольку команды обновят `results/`.

```sh
uv run --locked --group train python -m scripts.export_results "<series>"
uv run --locked --group train python -m scripts.predict_test --series "<series>" --version "<version>" --weights "<weights>"
uv run --locked --group train python -m scripts.paired --version "<version>"
uv run --locked --group train python -m scripts.figures
```

Сначала программа проверяет SHA-256 и извлекает результаты восьми запусков. Затем повторяет предсказания для 03, 05 и 06 и сравнивает их на одинаковых кадрах. Локальные подсчёты сохраняются отдельно в `results/local_counts.csv`. Чтобы увидеть обновлённые примеры в HTML, повторите сборку галереи и отчёта.
