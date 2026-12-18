"""Build tables and plots from saved events and evaluation files."""

import csv
import io
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from hw1.storage import series_lock, write_bytes

SCENARIOS = (
    "Базовое дообучение",
    "Разморозка со снижением LR",
    "Разморозка со снижением LR + аугментация",
    "Разморозка со снижением LR + аугментация + псевдометки",
)
MODELS = ("yolo11n", "faster")
SCORES = ("map50_95", "ap50", "precision", "recall", "threshold")


def _read(path: Path) -> dict:
    if not path.exists():
        return {}
    obj = json.loads(path.read_text("utf8"))
    if not isinstance(obj, dict):
        raise ValueError(f"Ожидается объект JSON в {path}")
    return obj


def _score(value: float | int, field: str) -> float | int:
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"Неверная метрика {field}: {value}")
    return value


def _events(folder: Path) -> list[dict]:
    path = folder / "events.jsonl"
    if not path.exists():
        return []
    unique = {}
    lines = path.read_text("utf8").splitlines(keepends=True)
    for i, line in enumerate(lines):
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            if i == len(lines) - 1 and not line.endswith("\n"):
                break
            raise
        if (
            event["run_id"] != folder.name
            or event.get("series", folder.parent.name) != folder.parent.name
        ):
            raise ValueError(f"Чужой журнал в {folder}")
        step = event["step"]
        if type(step) is not int or step < 0:
            raise ValueError(f"Неверный шаг в {folder}")
        unique[step, event["type"]] = event
    return [unique[key] for key in sorted(unique)]


def collect(series: Path) -> tuple[list[dict], dict]:
    """Read the eight runs in ID order and reconstruct their validation curves."""
    meta = _read(series / "series.json")
    if not meta:
        raise ValueError(f"Не найдено описание серии {series.name}")
    rows = []
    curves = {}
    for i in range(8):
        rid = f"{i + 1:02d}"
        folder = series / rid
        model = MODELS[i // 4]
        config = _read(folder / "config.json")
        status = _read(folder / "status.json")
        smoke = meta.get("profile") == "smoke"
        test = {} if smoke else _read(folder / "test.json")
        events = _events(folder)
        for obj in (config, test):
            for key, expected in (
                ("model", model),
                ("run_id", rid),
                ("run", rid),
                ("series", series.name),
                ("data_id", meta.get("data_id")),
            ):
                if key in obj and expected is not None and obj[key] != expected:
                    raise ValueError(f"{rid}: несовместимое поле {key}")
        points = [
            (e["step"], _score(e["map50_95"], "val"))
            for e in events
            if e["type"] == "val" and e.get("map50_95") is not None
        ]
        curves[rid] = points
        best = max(points, key=lambda pair: pair[1], default=(None, None))
        if smoke:
            test = next(
                (e for e in events if e["type"] == "validation_scores" and e["step"] == best[0]), {}
            )
            if test and test.get("map50_95") != best[1]:
                raise ValueError(f"{rid}: расходятся оценки val")
        times = [e["time"] for e in events if "time" in e]
        peak = max((e["peak_mib"] for e in events if "peak_mib" in e), default=None)
        pseudo = next((e for e in reversed(events) if e["type"] == "pseudo"), {})
        phase = status.get("phase", "missing" if not folder.exists() else "incomplete")
        reason = status.get("error") or ""
        if phase == "complete" and test and (not points or not config):
            phase = "incomplete"
            reason = "Нет конфигурации или валидации для выбора best"
        if phase == "complete" and not test:
            phase = "incomplete" if smoke else "no_test"
        if phase == "complete" and any(
            test.get(k) is None for k in ("map50_95", "ap50", "threshold")
        ):
            phase = "incomplete"
        if (
            phase == "complete"
            and not smoke
            and (test.get("split", "test") != "test" or test.get("best_step", best[0]) != best[0])
        ):
            raise ValueError(f"{rid}: тест относится к другой выборке или контрольной точке")
        if phase != "complete":
            reason = reason or {
                "missing": "Запуск отсутствует",
                "no_test": "Нет итоговой оценки test",
            }.get(phase, "Запуск не завершён")
        else:
            reason = " | ".join(test.get("notes", []))
        row = dict(
            run_id=rid,
            split="val" if smoke else "test",
            model=model,
            scenario=SCENARIOS[i % 4],
            status=phase,
            seed=config.get("settings", {}).get("seed", meta.get("settings", {}).get("seed")),
            data_id=config.get("data_id", meta.get("data_id")),
            steps=status.get("step", max((e["step"] for e in events), default=None)),
            elapsed_s=status.get(
                "elapsed_s", round(max(times) - min(times), 3) if len(times) > 1 else None
            ),
            peak_mib=status.get("peak_mib", peak),
            best_step=best[0],
            best_val=best[1],
            pseudo_frames=pseudo.get("accepted"),
            pseudo_boxes=pseudo.get("boxes"),
            reason=reason,
            synthetic=meta.get("synthetic", False),
        )
        for key in SCORES:
            value = test.get(key) if phase == "complete" else None
            row[key] = None if value is None else _score(value, key)
        for key in ("pseudo_coverage", "pseudo_precision", "pseudo_recall"):
            value = test.get(key) if phase == "complete" and rid in {"04", "08"} else None
            row[key] = None if value is None else _score(value, key)
        rows.append(row)
    return rows, curves


def _csv(path: Path, rows: list[dict]) -> None:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    write_bytes(path, stream.getvalue().encode("utf-8-sig"))


def write_summary(series: Path) -> list[dict]:
    """Export a row for each scenario, including incomplete runs."""
    rows, _ = collect(series)
    _csv(series / "summary.csv", rows)
    return rows


def build_report(root: Path, series: str) -> Path:
    """Rebuild the report without touching models or event logs."""
    from hw1.plots import plot_comparison, plot_learning

    folder = (root / "runs" / series).resolve()
    if (
        not series
        or folder.parent != (root / "runs").resolve()
        or folder.name != series
        or not folder.is_dir()
    ):
        raise ValueError("Укажите имя существующей серии внутри runs")
    with series_lock(folder), TemporaryDirectory(dir=folder) as temp:
        rows, curves = collect(folder)
        demo = rows[0]["synthetic"]
        smoke = rows[0]["split"] == "val"
        staged = Path(temp)
        _csv(staged / "summary.csv", rows)
        plot_comparison(rows, staged / "comparison.png", synthetic=demo, smoke=smoke)
        plot_learning(curves, staged / "learning.png", synthetic=demo, smoke=smoke)
        title = (
            "Синтетическая проверка · искусственные рамки"
            if demo
            else f"Серия {series} · DUT Anti-UAV Detection"
        )
        note = (
            "Значения сгенерированы для проверки отчёта. Ранжировать по ним модели нельзя."
            if demo
            else (
                "Один датасет и один seed на сценарий ограничивают переносимость выводов. "
                "В DUT могут встречаться визуально близкие кадры."
            )
        )
        if smoke:
            title = f"Локальная проверка DUT · {series}"
            note = (
                "Лучшие значения на малой части val. Сравнение проверяет работу кода. "
                "Итоговая выборка test не использовалась."
            )
        text = [
            f"# {title}",
            note,
            "Каждый запуск независим. Для каждой архитектуры все четыре сценария используют "
            "один стартовый снимок. В базовом сценарии все обучаемые группы открыты с первого "
            "шага, а LR постоянный.",
            "![Сравнение mAP](comparison.png)",
            "![Валидация](learning.png)",
            "Показатели приведены от 0 до 1. Прочерк означает отсутствие оценки. "
            "При равной валидационной mAP выбран первый шаг. "
            "Время берётся из статуса или по интервалу между событиями.",
            "| ID | Модель | Сценарий | Шаг best | mAP50–95 | AP50 | "
            "Precision | Recall | Статус |\n"
            "|---|---|---|---:|---:|---:|---:|---:|---|",
        ]

        def fmt(value: str | float | int | None) -> str:
            if value is None:
                return "—"
            if isinstance(value, float):
                return f"{value:.3f}"
            return str(value)

        lines = [
            "| "
            + " | ".join(
                fmt(row[k])
                for k in (
                    "run_id",
                    "model",
                    "scenario",
                    "best_step",
                    "map50_95",
                    "ap50",
                    "precision",
                    "recall",
                    "status",
                )
            )
            + " |"
            for row in rows
        ]
        text[-1] += "\n" + "\n".join(lines)
        text.extend(f"{row['run_id']} — {row['reason']}" for row in rows if row["reason"])
        (staged / "report.md").write_text("\n\n".join(text) + "\n", encoding="utf8")
        for path in staged.iterdir():
            path.replace(folder / path.name)
    return folder
