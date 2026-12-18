"""Regression checks for the paired test analysis and the figure crops."""

import pytest

from scripts.gallery import view
from scripts.paired import detections, size_bin


@pytest.mark.parametrize(
    ("side", "label"), [(15, "<16"), (16, "16–32"), (32, "32–64"), (64, "64+")]
)
def test_size_boundary(side: int, label: str) -> None:
    frame = {"width": 1280, "height": 720, "boxes": [[0, 0, side * 2, side * 2]]}
    assert size_bin(frame) == label


def test_confidence_order_and_duplicate() -> None:
    box = [10, 20, 30, 40]
    pred = {"boxes": [box, box, box], "scores": [0.5, 0.49, 0.9]}
    assert detections(pred, [box], 0.5) == [
        {"box": box, "score": 0.9, "hit": True},
        {"box": box, "score": 0.5, "hit": False},
    ]
    assert detections({"boxes": [], "scores": []}, [box], 0.5) == []


def test_crop_includes_false_alarm_at_edge() -> None:
    frame = {
        "width": 1280,
        "height": 720,
        "boxes": [[8, 14, 18, 24]],
        "03": [],
        "05": [{"box": [1160, 600, 1280, 720]}],
    }
    assert view(frame) == (0, 0, 1280, 720)
