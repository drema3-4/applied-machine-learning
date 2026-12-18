"""Draw the same crop for the annotations and both detectors, without running Torch."""

import argparse
import hashlib
import json
from pathlib import Path

from matplotlib import patheffects
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from PIL import Image

from scripts.figures import GRAY, INK

TRUTH = "#ffcf3d"
MATCH = "#41f3c3"
FALSE_ALARM = "#ff694c"


def view(frame: dict) -> tuple[float, float, float, float]:
    """Fit the union of truth and both sets of predictions in a shared 16:9 view."""
    boxes = frame["boxes"] + [item["box"] for run in ("03", "05") for item in frame[run]]
    left, top, right, bottom = zip(*boxes, strict=True)
    x1, y1, x2, y2 = min(left), min(top), max(right), max(bottom)
    width = min(frame["width"], max(128, (x2 - x1) * 1.6, (y2 - y1) * 2.6))
    height = width * 9 / 16
    x = max(0, min((x1 + x2 - width) / 2, frame["width"] - width))
    y = max(0, min((y1 + y2 - height) / 2, frame["height"] - height))
    return x, y, x + width, y + height


def outline(ax: Axes, box: tuple | list, color: str) -> None:
    """Keep box edges visible on sky and textured backgrounds."""
    x, y, x2, y2 = box
    patch = Rectangle((x, y), x2 - x, y2 - y, fill=False, edgecolor=color, linewidth=1.8)
    patch.set_path_effects([patheffects.withStroke(linewidth=3, foreground="#142637")])
    ax.add_patch(patch)


def panel(key: str, frame: dict, version: Path) -> Figure:
    """Place the original frame next to the reference and the two matched views."""
    path = version / "images" / (key + ".jpg")
    if hashlib.sha256(path.read_bytes()).hexdigest() != frame["sha256"]:
        raise ValueError(f"Unexpected image for {key}")
    bounds = view(frame)
    x, y, x2, y2 = bounds
    figure = Figure(figsize=(15, 3.15), dpi=110)
    with Image.open(path) as image:
        for i, (name, run) in enumerate(
            (
                (key, None),
                ("Разметка DUT", None),
                ("YOLO11n · 03", "03"),
                ("Faster R-CNN · 05", "05"),
            )
        ):
            ax = figure.add_axes((0.012 + i * 0.248, 0.18, 0.234, 0.65))
            ax.imshow(image, interpolation="bilinear", extent=(0, image.width, image.height, 0))
            ax.set_axis_off()
            ax.set_title(name, loc="left", weight="bold", color=INK, fontsize=14, pad=8)
            if i == 0:
                outline(ax, bounds, "#ffffff")
                caption = f"Кадр {image.width} × {image.height}"
            else:
                ax.set_xlim(x, x2)
                ax.set_ylim(y2, y)
                if run is None:
                    for box in frame["boxes"]:
                        outline(ax, box, TRUTH)
                    caption = (
                        ("Рамка  " if len(frame["boxes"]) == 1 else "Рамки  ")
                        + " и ".join(
                            f"{right - left}×{bottom - top}"
                            for left, top, right, bottom in frame["boxes"]
                        )
                        + " px"
                    )
                else:
                    descriptions = []
                    for obj in frame[run]:
                        outline(ax, obj["box"], MATCH if obj["hit"] else FALSE_ALARM)
                        status = "TP" if obj["hit"] else "FP"
                        descriptions.append(f"{status} {obj['score']:.4f}".replace(".", ","))
                    caption = "   ·   ".join(descriptions) or "Нет рамок выше порога"
            ax.text(0, -0.16, caption, transform=ax.transAxes, color=GRAY, fontsize=12)
    return figure


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", type=Path, required=True)
    args = parser.parse_args()
    examples = json.loads(Path("results/examples.json").read_text("utf8"))
    folder = Path("results/gallery")
    folder.mkdir(parents=True, exist_ok=True)
    for key, frame in examples.items():
        fig = panel(key, frame, args.version)
        fig.savefig(folder / f"{Path(key).name}.jpg", pil_kwargs={"quality": 95})
