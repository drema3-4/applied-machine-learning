"""Rebuild report charts from the compact tables. No models or images required."""

import csv
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

RESULTS = Path("results")
INK = "#162e44"
GRAY = "#51677a"
TEAL = "#00796d"
BLUE = "#3754ac"
ORANGE = "#c7531d"
NAMES = ("Базовый", "Разморозка + LR", "+ Отражение", "+ Псевдометки")


def table(name: str) -> list[dict[str, str]]:
    """Read the fixed order of the exported CSV rows."""
    with (RESULTS / name).open(encoding="utf8") as file:
        return list(csv.DictReader(file))


def style(ax: Axes) -> None:
    """Keep the scale visible without a heavy border."""
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dce4ec", linewidth=0.8)
    ax.tick_params(length=0, pad=8, labelcolor=GRAY)


def canvas(title: str, subtitle: str) -> Figure:
    """Use the same typography and page width for every figure."""
    fig = Figure(figsize=(12, 5.25))
    fig.text(0.055, 0.895, title, weight="bold", size=19, color=INK)
    fig.text(0.055, 0.823, subtitle, size=11.5, color=GRAY)
    return fig


def bars(by_size: bool) -> Figure:
    """Compare either test mAP by scenario or recall by target size."""
    if by_size:
        rows = table("sizes.csv")
        title = "Как размер дрона связан с полнотой"
        subtitle = "Полнота, %    /    один дрон в кадре    /    размер на входе сети"
        groups = [
            ("YOLO11n · 03", TEAL, "03"),
            ("Faster R-CNN · 05", BLUE, "05"),
            ("Faster R-CNN · 06", ORANGE, "06"),
        ]
        labels = [f"{r['size'].replace('–', '-')} px\nn = {r['frames']}" for r in rows]
        values = [
            [100 * int(r[f"tp_{run}"]) / int(r["frames"]) for r in rows] for _, _, run in groups
        ]
    else:
        rows = table("summary.csv")
        title = "Качество на тестовой выборке"
        subtitle = "mAP50-95, %    /    1 661 кадр    /    восемь независимых запусков"
        groups = [("YOLO11n", TEAL, ""), ("Faster R-CNN", BLUE, "")]
        labels = list(NAMES)
        values = [[100 * float(r["map50_95"]) for r in rows[i : i + 4]] for i in (0, 4)]
    fig = canvas(title, subtitle)
    ax = fig.add_axes((0.075, 0.15, 0.9, 0.535))
    style(ax)
    positions = np.arange(len(labels))
    width = 0.72 / len(groups)
    for i, ((name, color, _), scores) in enumerate(zip(groups, values, strict=True)):
        x = positions + width * (i - (len(groups) - 1) / 2)
        bars = ax.bar(x, scores, width=width * 0.91, color=color, label=name)
        fmt = ".1f" if by_size else ".2f"
        ax.bar_label(
            bars,
            labels=[format(s, fmt).replace(".", ",") for s in scores],
            padding=4,
            fontsize=10.5,
            weight="bold",
            color=color,
        )
    ax.set_xticks(positions, labels)
    ax.set_ylim(0, 115 if by_size else 65)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.015), ncols=len(groups), frameon=False)
    return fig


def learning() -> Figure:
    """Plot all twelve validation points, including the teacher snapshot at 3900."""
    rows = table("validation.csv")
    fig = canvas(
        "Динамика качества на валидации",
        "mAP50-95, %    /    шаги SGD    /    заливка показывает этап с псевдометками в 04 и 08",
    )
    for j, title in enumerate(("YOLO11n", "Faster R-CNN")):
        ax = fig.add_axes((0.065 + j * 0.49, 0.18, 0.415, 0.5))
        style(ax)
        ax.set_title(title, loc="left", weight="bold", pad=12, color=INK)
        ax.axvspan(3900, 5200, color="#fff0df")
        for i, (color, line) in enumerate(
            zip((GRAY, BLUE, TEAL, ORANGE), ("-", "-", "-", "--"), strict=True)
        ):
            run = f"{4 * j + i + 1:02d}"
            points = [r for r in rows if r["run_id"] == run]
            x = [int(r["step"]) for r in points]
            y = [100 * float(r["map50_95"]) for r in points]
            ax.plot(
                x,
                y,
                color=color,
                lw=2,
                ls=line,
                marker="o" if i != 3 else None,
                ms=4,
                label=NAMES[i],
            )
        ax.set_xticks([520, 1300, 2600, 3900, 5200])
        ax.set_xlim(350, 5390)
        ax.set_ylim(0, 50)
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="lower center",
        ncols=4,
        frameon=False,
        bbox_to_anchor=(0.5, 0.005),
    )
    return fig


if __name__ == "__main__":
    mpl.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "dut", "font.size": 11})
    for name, chart in (
        ("comparison", bars(False)),
        ("learning", learning()),
        ("sizes", bars(True)),
    ):
        chart.savefig(RESULTS / f"{name}.svg", metadata={"Date": None})
