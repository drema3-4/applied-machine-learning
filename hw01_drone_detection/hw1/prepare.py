"""Validate DUT Detection archives and build reproducible manifests."""

import csv
import hashlib
import json
import random
import re
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

from PIL import Image, ImageDraw, ImageOps
from tqdm import tqdm

ARCHIVES = {
    "train": "14f927290556df60e23cedfa80dffc10dc21e4a3b6843e150cfc49644376eece",
    "val": "238be0ceb3e7c5be6711ee3247e49df2750d52f91f54f5366c68bebac112ebf8",
    "test": "a671989a01cff98c684aeb084e59b86f4152c50499d86152eb970a9fc7fb1cbe",
}
COUNTS = {"train": 5200, "val": 2600, "test": 2200}
MANIFESTS = ("labeled", "unlabeled", "val", "test")
PRIORITY = {"test": 0, "val": 1, "train": 2}
CONVENTION = "one_based_exclusive"
Box = tuple[int, int, int, int]


def _hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _json(obj: object) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False)


@dataclass
class Record:
    """A source image, its annotations and the outcome of the integrity checks."""

    split: str
    stem: str
    sha256: str = ""
    size: tuple[int, int] = (0, 0)
    raw: list[Box] = field(default_factory=list)
    boxes: list[Box] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    status: str = "accepted"
    kept: str = ""

    @property
    def key(self) -> str:
        """Identify a frame by its split and filename stem."""
        return f"{self.split}/{self.stem}"

    @property
    def member(self) -> str:
        """Return the JPEG path inside the split archive."""
        return f"{self.split}/img/{self.stem}.jpg"


def _validate(boxes: list[Box], size: tuple[int, int]) -> None:
    width, height = size
    for box in boxes:
        if len(box) != 4 or any(type(value) is not int for value in box):
            raise ValueError("invalid_coordinates")
        x1, y1, x2, y2 = box
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError("invalid_geometry")


def parse_voc(
    xml: bytes, image_size: tuple[int, int], convention: str = CONVENTION
) -> tuple[list[Box], list[Box]]:
    """Read VOC coordinates and convert them to half-open xyxy boxes."""
    if convention not in (CONVENTION, "one_based_inclusive"):
        raise ValueError("unknown_convention")
    root = ET.fromstring(xml)
    if root.tag != "annotation":
        raise ValueError("invalid_root")
    size = tuple(int(root.findtext(f"size/{axis}", "")) for axis in ("width", "height"))
    if size != image_size:
        raise ValueError("size_mismatch")
    raw = []
    boxes = []
    for obj in root.findall("object"):
        if obj.findtext("name") != "UAV":
            raise ValueError("unexpected_class")
        x_min, y_min, x_max, y_max = (
            int(obj.findtext(f"bndbox/{name}", "")) for name in ("xmin", "ymin", "xmax", "ymax")
        )
        raw.append((x_min, y_min, x_max, y_max))
        # DUT stores one-based exclusive maxima, including width + 1 at the right edge.
        offset = int(convention == CONVENTION)
        boxes.append((x_min - 1, y_min - 1, x_max - offset, y_max - offset))
    return raw, boxes


def iter_pairs(source: Path) -> Iterator[Record]:
    """Pair JPEG and XML entries inside the original ZIP files."""
    for split in ARCHIVES:
        with ZipFile(source / f"{split}.zip") as archive:
            members: dict[str, list[str]] = defaultdict(list)
            for info in archive.infolist():
                name = info.filename
                if name in {f"{split}/", f"{split}/img/", f"{split}/xml/"}:
                    continue
                match = re.fullmatch(rf"{split}/(img|xml)/([0-9]{{5}})\.(jpg|xml)", name)
                if not match or (match[1], match[3]) not in {("img", "jpg"), ("xml", "xml")}:
                    raise ValueError(f"{split}.zip: недопустимый путь {name!r}")
                members[match[2]].append(match[1])
            for stem in tqdm(sorted(members), desc=f"Проверка {split}", unit="кадр", mininterval=5):
                row = Record(split, stem)
                if sorted(members[stem]) != ["img", "xml"]:
                    row.status = "excluded"
                    row.reasons.append("missing_or_duplicate_member")
                    yield row
                    continue
                try:
                    data = archive.read(row.member)
                    row.sha256 = hashlib.sha256(data).hexdigest()
                    with Image.open(BytesIO(data), formats=["JPEG"]) as image:
                        image.convert("RGB").close()
                        row.size = image.size
                    xml = archive.read(f"{split}/xml/{stem}.xml")
                    row.raw, row.boxes = parse_voc(xml, row.size)
                    if not row.boxes:
                        raise ValueError("empty_xml")
                    if any(
                        x_max > row.size[0] or y_max > row.size[1] for _, _, x_max, y_max in row.raw
                    ):
                        row.reasons.append("boundary_check")
                    _validate(row.boxes, row.size)
                except (
                    ET.ParseError,
                    OSError,
                    ValueError,
                    BadZipFile,
                    Image.DecompressionBombError,
                ) as error:
                    row.status = "excluded"
                    row.reasons.append(f"{type(error).__name__}: {error}")
                yield row


def _read_review(path: Path) -> dict[str, dict[str, str]]:
    decisions = {}
    if path.exists():
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != ["key", "sha256", "action", "reason", "boxes"]:
                raise ValueError("Проверьте заголовок review.csv")
            for item in reader:
                key = item["key"]
                if (
                    key in decisions
                    or None in item
                    or None in item.values()
                    or not item["reason"].strip()
                ):
                    raise ValueError(f"Недопустимая строка review.csv: {key}")
                decisions[key] = item
    return decisions


def resolve_duplicates(records: list[Record], decisions: dict[str, dict[str, str]]) -> None:
    """Resolve exact duplicates using the decisions recorded in review.csv."""
    groups = defaultdict(list)
    unknown = decisions.keys() - {r.key for r in records}
    if unknown:
        raise ValueError(f"Неизвестные ключи review.csv: {sorted(unknown)}")
    selected = set()
    for row in records:
        choice = decisions.get(row.key)
        if choice:
            if not row.sha256 or choice["sha256"] != row.sha256:
                raise ValueError(f"Устаревший SHA-256 в review.csv: {row.key}")
            action = choice["action"]
            row.reasons.append(f"{action}: {choice['reason']}")
            if action == "exclude":
                row.status = "excluded"
            elif action in {"keep", "replace"}:
                if action == "replace":
                    if row.size == (0, 0) or not row.raw:
                        raise ValueError(f"Нет исходных рамок: {row.key}")
                    replacement = json.loads(choice["boxes"])
                    if (
                        not isinstance(replacement, list)
                        or not replacement
                        or not all(isinstance(b, list) for b in replacement)
                    ):
                        raise ValueError(f"Проверьте рамки: {row.key}")
                    row.boxes = [tuple(b) for b in replacement]
                    _validate(row.boxes, row.size)
                    row.status = "accepted"
                if row.status != "accepted":
                    raise ValueError(f"Нельзя сохранить ошибочную пару: {row.key}")
                selected.add(row.key)
            else:
                raise ValueError(f"Неизвестное действие: {action}")
        if row.sha256:
            groups[row.sha256].append(row)
    for group in groups.values():
        candidates = [r for r in group if r.status == "accepted"]
        if not candidates:
            continue
        chosen = [r for r in candidates if r.key in selected]
        priority = min(PRIORITY[r.split] for r in group)
        if len(chosen) > 1 or (chosen and PRIORITY[chosen[0].split] != priority):
            raise ValueError(f"Конфликт решений: {[r.key for r in group]}")
        conflict = len({tuple(sorted(r.boxes)) for r in candidates}) > 1
        if (conflict and not chosen) or all(PRIORITY[r.split] != priority for r in candidates):
            for row in candidates:
                row.status = "excluded"
                row.reasons.append("unresolved_duplicate")
            continue
        winner = chosen[0] if chosen else min(candidates, key=lambda r: (PRIORITY[r.split], r.stem))
        for row in candidates:
            row.kept = winner.key
            if row != winner:
                row.status = "duplicate"
                row.reasons.append("different_boxes" if conflict else "same_image")


def split_train(
    records: list[Record], seed: int, fraction: float = 0.2
) -> tuple[list[Record], list[Record]]:
    """Hold out a seeded fraction of training labels for the teacher experiments."""
    if not 0 < fraction < 1:
        raise ValueError("Доля скрытых данных должна быть между 0 и 1")
    train = sorted(
        (r for r in records if r.split == "train" and r.status == "accepted"), key=lambda r: r.key
    )
    hidden = set(random.Random(seed).sample([r.key for r in train], round(len(train) * fraction)))
    return [r for r in train if r.key not in hidden], [r for r in train if r.key in hidden]


def _write_audit(folder: Path, rows: list[Record]) -> None:
    with (folder / "audit.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["split", "stem", "sha256", "status", "reasons", "kept"])
        for row in rows:
            writer.writerow(
                [row.split, row.stem, row.sha256, row.status, _json(row.reasons), row.kept]
            )
    # Keep original coordinates out of the training manifests.
    with (folder / "holdout/original.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(_json({"key": row.key, "raw": row.raw, "converted": row.boxes}) + "\n")


def _save_images(source: Path, folder: Path, rows: list[Record]) -> None:
    review = [
        r for r in rows if r.reasons and r.reasons != ["same_image"] and r.sha256 and r.size[0]
    ]
    # Place conflicting annotations for a frame side by side.
    review.sort(key=lambda r: (r.sha256, r.key))
    tiles = {r.key: i for i, r in enumerate(review)}
    sheet = Image.new("RGB", (5 * 260, max(1, (len(tiles) + 4) // 5) * 180), "#172334")
    draw = ImageDraw.Draw(sheet)
    for split in ARCHIVES:
        dest = folder / "images" / split
        dest.mkdir(parents=True)
        with ZipFile(source / f"{split}.zip") as archive:
            selected = [
                r for r in rows if r.split == split and (r.status == "accepted" or r.key in tiles)
            ]
            for row in tqdm(selected, desc=f"Запись {split}", unit="кадр", mininterval=5):
                data = archive.read(row.member)
                if hashlib.sha256(data).hexdigest() != row.sha256:
                    raise ValueError(f"Исходник изменился: {row.key}")
                if row.status == "accepted":
                    (dest / f"{row.stem}.jpg").write_bytes(data)
                if row.key in tiles:
                    y, x = divmod(tiles[row.key], 5)
                    left, top = 260 * x, 180 * y
                    draw.text((left + 5, top + 3), f"{row.key}  {row.status}", fill="white")
                    with Image.open(BytesIO(data)) as img:
                        thumb = ImageOps.contain(img.convert("RGB"), (254, 152))
                    pen = ImageDraw.Draw(thumb)
                    for x1, y1, x2, y2 in row.boxes:
                        if 0 <= x1 <= x2 <= row.size[0] and 0 <= y1 <= y2 <= row.size[1]:
                            pen.rectangle(
                                (
                                    min(thumb.width - 1, x1 * thumb.width / img.width),
                                    min(thumb.height - 1, y1 * thumb.height / img.height),
                                    min(thumb.width - 1, x2 * thumb.width / img.width),
                                    min(thumb.height - 1, y2 * thumb.height / img.height),
                                ),
                                outline="#ff245a",
                                width=2,
                            )
                    sheet.paste(thumb, (left + 3, top + 21))
    sheet.save(folder / "holdout/review.jpg", quality=92)


def _manifest(path: Path, rows: list[Record], *, labeled: bool = True) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            item = {
                "key": row.key,
                "path": f"images/{row.key}.jpg",
                "sha256": row.sha256,
                "width": row.size[0],
                "height": row.size[1],
            }
            if labeled:
                item.update(boxes=row.boxes, labels=[0] * len(row.boxes))
            stream.write(_json(item) + "\n")


def verify_dataset(folder: Path, identity: dict) -> None:
    """Check all saved checksums and reject a different preparation recipe."""
    summary = json.loads((folder / "summary.json").read_text(encoding="utf8"))
    if summary["identity"] != identity:
        raise ValueError("Версия данных не соответствует параметрам")
    required = {"audit.csv", "holdout/hidden.jsonl", "holdout/original.jsonl", "holdout/review.jpg"}
    required.update(f"manifests/{name}.jsonl" for name in MANIFESTS)
    if set(summary["checksums"]) != required:
        raise ValueError("Неполный реестр контрольных сумм")
    for filename, digest in summary["checksums"].items():
        if _hash(folder / filename) != digest:
            raise ValueError(f"Контрольная сумма изменилась: {filename}")
    seen = set()
    keys = set()
    hidden = {}
    for name in MANIFESTS:
        path = folder / "manifests" / f"{name}.jsonl"
        items = [json.loads(line) for line in path.read_text("utf8").splitlines()]
        if len(items) != summary["counts"][name]:
            raise ValueError(f"Число записей изменилось: {name}")
        for item in tqdm(items, desc=f"Сверка {name}", unit="кадр", mininterval=5):
            key = item["key"]
            split = name if name in ("val", "test") else "train"
            if not re.fullmatch(rf"{split}/[0-9]{{5}}", key) or item["path"] != f"images/{key}.jpg":
                raise ValueError(f"Неверный путь: {key}")
            digest = item["sha256"]
            if key in keys or digest in seen or _hash(folder / item["path"]) != digest:
                raise ValueError(f"Дубликат или повреждение JPEG: {key}")
            seen.add(digest)
            keys.add(key)
            if name == "unlabeled":
                if set(item) != {"path", "key", "width", "height", "sha256"}:
                    raise ValueError("Утечка скрытой разметки")
                hidden[key] = digest
            else:
                _validate(item["boxes"], (item["width"], item["height"]))
                if item["labels"] != [0] * len(item["boxes"]):
                    raise ValueError(f"Неверный класс: {key}")
    for line in (folder / "holdout/hidden.jsonl").read_text("utf8").splitlines():
        obj = json.loads(line)
        if hidden.pop(obj["key"], None) != obj["sha256"]:
            raise ValueError("Несовпадение скрытых ключей")
        _validate(obj["boxes"], (obj["width"], obj["height"]))
    if hidden:
        raise ValueError("Неполная скрытая разметка")
    with (folder / "audit.csv").open(encoding="utf8", newline="") as stream:
        audit = list(csv.DictReader(stream))
    accepted = {r["split"] + "/" + r["stem"] for r in audit if r["status"] == "accepted"}
    if (
        accepted != keys
        or Counter(r["split"] for r in audit) != COUNTS
        or Counter(r["status"] for r in audit) != summary["status"]
        or sum(1 for _ in (folder / "images").rglob("*.jpg")) != len(keys)
    ):
        raise ValueError("Нарушен баланс аудита")


def dataset_identity(
    data_root: Path, seed: int = 42
) -> tuple[Path, dict, dict[str, dict[str, str]]]:
    """Return the version path, integrity metadata and reviewed annotations.

    The hash includes this module's source, so even a comment changes the
    directory name. Compare manifest digests to check split equivalence.
    """
    decisions = _read_review(data_root / "review.csv")
    identity = {
        "archives": ARCHIVES,
        "seed": seed,
        "fraction": 0.2,
        "coordinates": CONVENTION,
        "review_sha256": hashlib.sha256(_json(decisions).encode()).hexdigest(),
        "rules_sha256": hashlib.sha256(Path(__file__).read_text("utf8").encode()).hexdigest(),
    }
    data_id = hashlib.sha256(_json(identity).encode()).hexdigest()[:16]
    return data_root / "prepared" / data_id, identity, decisions


def prepare_dataset(source: Path, data_root: Path, *, seed: int = 42) -> Path:
    """Check the ZIP digests and atomically publish a verified dataset version."""
    for split, expected in ARCHIVES.items():
        path = source / f"{split}.zip"
        print(f"SHA-256: {path.name}", flush=True)
        if _hash(path) != expected:
            raise ValueError(f"Не совпадает SHA-256: {path}")
    target, identity, decisions = dataset_identity(data_root, seed)
    data_id = target.name
    prepared = target.parent
    prepared.mkdir(parents=True, exist_ok=True)
    if target.exists():
        verify_dataset(target, identity)
        return target

    rows = list(iter_pairs(source))
    if Counter(row.split for row in rows) != COUNTS:
        raise ValueError("Неполный набор пар DUT")
    resolve_duplicates(rows, decisions)
    labeled, unlabeled = split_train(rows, seed, identity["fraction"])
    groups = {"labeled": labeled, "unlabeled": unlabeled}
    for split in ("val", "test"):
        groups[split] = [r for r in rows if r.split == split and r.status == "accepted"]
    with TemporaryDirectory(dir=prepared, prefix=".building-") as directory:
        folder = Path(directory) / data_id
        (folder / "manifests").mkdir(parents=True)
        (folder / "holdout").mkdir()
        _write_audit(folder, rows)
        _save_images(source, folder, rows)
        for name, group in groups.items():
            _manifest(folder / "manifests" / f"{name}.jsonl", group, labeled=name != "unlabeled")
        _manifest(folder / "holdout/hidden.jsonl", unlabeled)
        files = [
            folder / "audit.csv",
            *(folder / "manifests").iterdir(),
            *(folder / "holdout").iterdir(),
        ]
        summary = {
            "data_id": data_id,
            "identity": identity,
            "counts": {k: len(v) for k, v in groups.items()},
            "status": Counter(r.status for r in rows),
            "by_split": {k: Counter(r.status for r in rows if r.split == k) for k in ARCHIVES},
            "checksums": {f.relative_to(folder).as_posix(): _hash(f) for f in files},
        }
        (folder / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf8", newline="\n"
        )
        verify_dataset(folder, identity)
        try:
            folder.rename(target)
        except OSError:
            if not target.is_dir():
                raise
            verify_dataset(target, identity)
    return target
