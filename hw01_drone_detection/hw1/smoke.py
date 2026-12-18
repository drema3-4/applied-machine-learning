"""Run all eight scenarios on a small, isolated subset of DUT."""

from __future__ import annotations

import gc
import hashlib
import json
import random
import shutil
import tempfile
import tomllib
from pathlib import Path

import torch
from tqdm import tqdm

from hw1.experiment import run_experiment, save_initial_weights
from hw1.pseudo import EmptyPseudoError, checkpoint_hash
from hw1.report import build_report, collect
from hw1.storage import series_lock, write_json


def prepare_subset(source: Path, settings: dict) -> Path:
    """Copy only labeled, unlabeled and validation frames into a reproducible subset."""
    source = source.resolve()
    summary = json.loads((source / "summary.json").read_text("utf8"))
    if summary["data_id"] != source.name:
        raise ValueError("Неверная версия DUT")
    seen = set()
    files = {}
    images = {}
    for split in ("labeled", "unlabeled", "val"):
        name = f"manifests/{split}.jsonl"
        path = source / name
        if path.resolve() != path or checkpoint_hash(path) != summary["checksums"][name]:
            raise ValueError(f"Изменён {name}")
        rows = path.read_bytes().splitlines()
        count = settings[split]
        if not 0 < count <= len(rows):
            raise ValueError(f"Недопустимый размер {split}")
        rng = random.Random(f"{settings['seed']}:{split}")
        lines = rng.sample(rows, count)
        files[name] = b"\n".join(lines) + b"\n"
        for line in lines:
            row = json.loads(line)
            rel = row["path"]
            if (
                rel != f"images/{row['key']}.jpg"
                or (source / rel).resolve() != source / rel
                or not (source / rel)
                .resolve()
                .is_relative_to(source / "images" / ("val" if split == "val" else "train"))
            ):
                raise ValueError(f"Недопустимый путь {rel}")
            if row["sha256"] in seen or rel in images:
                raise ValueError("Пересечение кадров smoke")
            seen.add(row["sha256"])
            images[rel] = row["sha256"]
    digest = hashlib.sha256(source.name.encode() + b"".join(files.values())).hexdigest()
    dest = source.parent / f"smoke-{digest[:16]}"
    with tempfile.TemporaryDirectory(dir=source.parent) as temp:
        exists = dest.exists()
        folder = dest if exists else Path(temp) / dest.name
        if folder.is_symlink():
            raise ValueError("Перенаправленный каталог smoke")
        for name, data in files.items():
            path = folder / name
            if not exists:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
            if path.resolve() != path or path.read_bytes() != data:
                raise ValueError(f"Изменён {name}")
        for rel, sha in tqdm(images.items(), desc="Подвыборка DUT", unit="кадр"):
            path = folder / rel
            if not exists:
                path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source / rel, path)
            if path.resolve() != path or checkpoint_hash(path) != sha:
                raise ValueError(f"Повреждён {rel}")
        if not exists:
            folder.rename(dest)
    return dest


def smoke(root: Path, source: Path, device: str = "auto", *, folder: Path | None = None) -> Path:
    """Run short experiments without opening the test split or hidden labels."""
    settings = tomllib.loads((root / "config.toml").read_text("utf8"))["smoke"]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cudnn.deterministic = True
    if device == "cpu":
        torch.set_num_threads(1)
    if (
        not 2 <= settings["batch_size"] <= settings["labeled"]
        or settings["labeled"] % settings["batch_size"]
        or settings["checkpoint_interval"] < 1
    ):
        raise ValueError("Проверьте размер батча и интервал сохранения")
    version = prepare_subset(source, settings)
    parent = root / "runs"
    parent.mkdir(exist_ok=True)
    fresh = folder is None
    if fresh:
        folder = Path(tempfile.mkdtemp(dir=parent, prefix="smoke-"))
    print(folder, flush=True)
    meta = dict(
        profile="smoke",
        device=device,
        data_id=version.name,
        source_id=source.name,
        settings=settings,
    )
    failed = []
    with series_lock(folder):
        if fresh:
            meta["starts"] = save_initial_weights(root, folder, settings["seed"])
            write_json(folder / "series.json", meta)
        else:
            saved = json.loads((folder / "series.json").read_text("utf8"))
            if saved != meta | {"starts": saved["starts"]}:
                raise ValueError("Изменены настройки или данные smoke")
            meta = saved
        # Check both teachers early so an empty selection fails fast.
        for i in (4, 8, 1, 2, 3, 5, 6, 7):
            path = folder / f"{i:02d}"
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            try:
                run_experiment(root, version, path, meta)
            except EmptyPseudoError as exc:
                failed.append(path.name)
                status = json.loads((path / "status.json").read_text("utf8"))
                write_json(
                    path / "status.json", status | dict(phase="needs_review", error=str(exc))
                )
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
    build_report(root, folder.name)
    rows, curves = collect(folder)
    if failed or any(
        row["status"] != "complete" or len(curves[row["run_id"]]) != 5 for row in rows
    ):
        raise ValueError(f"Требуется разбор smoke {failed} в {folder}")
    return folder
