"""Tiny synthetic DUT archives with known defects."""

import hashlib
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pytest
from PIL import Image

from hw1 import prepare


@pytest.fixture
def archives(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Create three ZIP files and patch the expected checksums for this fixture."""
    folder = tmp_path / "вход с пробелами"
    folder.mkdir()
    counts = {"train": 10, "val": 2, "test": 2}
    hashes = {}
    for index, (split, count) in enumerate(counts.items()):
        path = folder / f"{split}.zip"
        with ZipFile(path, "w") as archive:
            for i in range(1, count + 1):
                key = f"{i:05d}"
                color = (i * 22, index * 85, 50)
                if split == "test" and i == 2:
                    color = (22, 0, 50)
                jpeg = BytesIO()
                Image.new("RGB", (20, 10), color).save(jpeg, "JPEG")
                archive.writestr(f"{split}/img/{key}.jpg", jpeg.getvalue())
                obj = """<object><name>UAV</name><bndbox><xmin>1</xmin><ymin>1</ymin>
                <xmax>21</xmax><ymax>11</ymax></bndbox></object>"""
                if split == "train":
                    if i == 2:
                        obj = ""
                    if i == 3:
                        obj += obj.replace("<ymax>11", "<ymax>1")
                    if i == 4:
                        obj = obj.replace("<xmax>21", "<xmax>22")
                xml = "<annotation><size><width>20</width><height>10</height></size>"
                xml += f"{obj}</annotation>"
                if split == "val" and i == 2:
                    xml = "<bad"
                archive.writestr(f"{split}/xml/{key}.xml", xml)
        hashes[split] = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(prepare, "ARCHIVES", hashes)
    monkeypatch.setattr(prepare, "COUNTS", counts)
    return folder
