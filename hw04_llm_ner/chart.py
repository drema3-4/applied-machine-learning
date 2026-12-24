"""Render the three main quantities on independent axes for the report."""

import csv
from html import escape
from pathlib import Path

TITLES = {
    "vote": "Голосование 3 из 5",
    "astra": "GPT-6.3 Astra",
    "gpt41": "GPT-4.1",
    "gemini": "Gemini 3.1 Pro Preview",
    "qwen4": "Qwen4 Max",
    "sonnet": "Claude Sonnet 5.6",
    "mini_hints": "Mini + словарь",
    "dictionary": "Словарь",
    "cascade": "Словарь + Qwen",
    "mini": "GPT-4.1 Mini",
    "qwen": "Qwen3 30B",
    "gepa": "Nano · GEPA",
    "few_repaired": "Nano · разбор троек",
    "few": "Nano · три примера",
    "compact": "Nano · строки",
    "short": "Nano · Caveman",
    "pony": "Nano · Ponytail",
    "en": "Nano · EN",
    "ru": "Nano · RU",
    "single": "Nano · по одному",
    "legacy": "Словарь NLP №3",
}


def render(directory: Path) -> None:
    with (directory / "metrics.csv").open(encoding="utf-8") as file:
        data = [row for row in csv.DictReader(file) if row["method"] in TITLES]
    data.sort(key=lambda r: float(r["f1"]), reverse=True)
    height = 146 + len(data) * 37
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1040" '
        f'height="{height}" viewBox="0 0 1040 {height}" role="img">',
        "<title>Точный F1, токены и время HTTP на 48 предложениях</title>",
        '<rect width="100%" height="100%" fill="#f7f8fa"/>',
        '<g font-family="Segoe UI, Arial, sans-serif" fill="#192d3e">',
    ]

    def label(
        x: int, y: int, text: str, size: int = 16, weight: int = 400
    ) -> None:
        parts.append(
            f'<text x="{x}" y="{y}" font-size="{size}" '
            f'font-weight="{weight}">{escape(text)}</text>'
        )

    label(26, 39, "Разметка 48 предложений", 25, 700)
    label(26, 77, "Метод", 15, 600)
    axes = [
        (250, "f1", "Точный F1", "#16756d"),
        (518, "tokens", "Токены", "#4e629e"),
        (786, "seconds", "Время API, с", "#a25a31"),
    ]
    for x, _, title, _ in axes:
        label(x, 77, title, 15, 600)
    for i, row in enumerate(data):
        y = 106 + 37 * i
        if i % 2 == 0:
            parts.append(
                f'<rect x="14" y="{y - 21}" width="1012" '
                f'height="34" rx="4" fill="#eaf0f4"/>'
            )
        label(26, y + 1, TITLES[row["method"]])
        for x, key, _, color in axes:
            value = float(row[key])
            scale = 1 if key == "f1" else max(float(r[key]) for r in data) or 1
            width = 154 * value / scale
            parts.append(
                f'<rect x="{x}" y="{y - 11}" width="{width:.2f}" '
                f'height="12" rx="3" fill="{color}"/>'
            )
            digits = {"f1": 3, "tokens": 0, "seconds": 1}[key]
            label(x + 164, y + 1, f"{value:.{digits}f}".replace(".", ","), 15)
    label(
        26,
        height - 20,
        "F1 — чем выше, тем лучше. Токены и время — чем меньше, "
        "тем лучше. У каждой колонки своя шкала.",
        14,
    )
    parts.append("</g></svg>")
    (directory / "comparison.svg").write_text(
        "\n".join(parts) + "\n", encoding="utf-8"
    )
