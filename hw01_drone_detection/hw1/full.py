"""Run the eight experiments and evaluate their frozen checkpoints."""

from __future__ import annotations

import gc
import json
import re
import shutil
import time
import tomllib
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from hw1.batches import BatchLoader, Mode, Target, build_loader
from hw1.calibration import calibrate_threshold
from hw1.config import build_stages
from hw1.experiment import create_run, run_experiment, save_initial_weights, seed_generators
from hw1.metrics import Policy, audit_pseudo
from hw1.models import build_detector
from hw1.prepare import dataset_identity, prepare_dataset, verify_dataset
from hw1.pseudo import EmptyPseudoError, checkpoint_hash
from hw1.report import MODELS, build_report, collect
from hw1.results import RunState, evaluate_best, read_checkpoint
from hw1.storage import series_lock, write_bytes, write_json
from hw1.train import start_training, train_step
from hw1.weights import get_weights


def _read(path: Path) -> dict:
    return json.loads(path.read_text("utf8"))


def _version(root: Path, version: Path, source: Path | None, seed: int) -> Path:
    if not version.exists():
        if source is None:
            raise ValueError("Для продолжения восстановите исходный каталог DUT")
        return prepare_dataset(source, root / "data", seed=seed)
    expected, identity, _ = dataset_identity(root / "data", seed)
    data_id = expected.name
    if version.name != data_id or _read(version / "summary.json")["data_id"] != data_id:
        raise ValueError("Для full нужна полная версия DUT с тем же seed и правилами")
    verify_dataset(version, identity)
    return version


def _gpu() -> dict:
    import torchvision

    if not torch.cuda.is_available():
        raise ValueError("CUDA недоступна. Проверьте драйвер, GPU и группу train")
    boxes = torch.tensor([[0.0, 0.0, 4.0, 4.0], [0.0, 0.0, 4.0, 4.0]], device="cuda")
    if torchvision.ops.nms(boxes, torch.tensor([0.9, 0.8], device="cuda"), 0.5).tolist() != [0]:
        raise RuntimeError("Проверка CUDA NMS не прошла")
    return dict(
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        torchvision=str(torchvision.__version__),
        cuda=torch.version.cuda,
    )


def _loader(version: Path, mode: Mode, settings: dict) -> BatchLoader:
    return build_loader(
        version,
        mode,
        size=(settings["size"],) * 2,
        batch_size=settings["batch_size"],
        seed=settings["seed"],
    )


def _measure(root: Path, version: Path, settings: dict, name: str) -> dict:
    seed_generators(settings["seed"])
    detector = build_detector(name, get_weights(root / "weights", name))
    detector.model.cuda()
    groups = tuple(k for k in detector.parameter_groups() if k != "fixed")
    stages = build_stages(
        groups,
        settings["end_steps"][name],
        settings["initial_lr"],
        settings["lr_factor"],
        baseline=True,
    )
    state = start_training(detector, stages)
    iterator = iter(_loader(version, "train", settings))

    def steps(n: int) -> None:
        for _ in tqdm(range(n), desc=f"Замер {name}", unit="шаг"):
            train_step(next(iterator), state)
        torch.cuda.synchronize()

    steps(settings["warmup"])
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    steps(settings["benchmark_steps"])
    seconds = (time.perf_counter() - start) / settings["benchmark_steps"]
    return dict(
        seconds_per_step=seconds,
        images_per_second=settings["batch_size"] / seconds,
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
    )


def _preflight(root: Path, version: Path, settings: dict, hardware: dict) -> dict:
    train = _loader(version, "train", settings)
    if (
        settings["batch_size"] < 2
        or settings["benchmark_steps"] < 1
        or settings["warmup"] < 1
        or settings["benchmark_steps"] + settings["warmup"]
        > len(train.dataset) // settings["batch_size"]
    ):
        raise ValueError("Недостаточно полных батчей для замера")
    if (
        min(settings["validation_interval"], settings["checkpoint_interval"]) < 1
        or not settings["thresholds"]
        or any(not 0.05 <= v <= 1 for v in settings["thresholds"])
    ):
        raise ValueError("Проверьте интервалы и пороги full")
    result = dict(hardware=hardware, data_id=version.name, settings=settings, timings={})
    for name in MODELS:
        ends = settings["end_steps"][name]
        if not ends[-2] < settings["teacher_step"][name] < ends[-1]:
            raise ValueError("Проверьте шаг учителя")
        result["timings"][name] = _measure(root, version, settings, name)
        gc.collect()
        torch.cuda.empty_cache()
        print(name, result["timings"][name], flush=True)
    result["training_hours_reference"] = (
        sum(
            result["timings"][m]["seconds_per_step"] * settings["end_steps"][m][-1] * 4
            for m in MODELS
        )
        / 3600
    )
    print(
        f"Ориентир по шагам SGD {result['training_hours_reference']:.2f} ч. "
        "Без валидации, теста, генерации, записи и поправки на заморозку.",
        flush=True,
    )
    return result


def _audit(run: RunState) -> dict | None:
    if run.pseudo is None:
        return None
    hidden = {}
    for line in (run.version / "holdout/hidden.jsonl").read_text("utf8").splitlines():
        obj = json.loads(line)
        hidden[obj["key"]] = Target(
            np.asarray(obj["boxes"], dtype=np.float32).reshape(-1, 4),
            np.asarray(obj["labels"]),
            "manual",
        )
    result = audit_pseudo(run.pseudo_targets(), hidden)
    write_json(run.folder / "audit.json", result)
    return result


def _finalize(root: Path, version: Path, path: Path, meta: dict) -> None:
    """Calibrate the selected model on validation data before opening the test split."""
    run = create_run(root, version, path, meta)
    payload = read_checkpoint(path / "best.pt", run)
    if payload["step"] != payload["meta"]["best_step"]:
        raise ValueError("Шаг best не соответствует снимку")
    detector = run.training.detector
    detector.model.load_state_dict(payload["model"])
    del payload
    settings = meta["settings"]
    val = _loader(version, "val", settings)
    grid = calibrate_threshold(detector, val, len(val), settings["thresholds"])
    write_json(path / "best_val.json", grid)
    # The teacher may have been created after the best validation step.
    latest = read_checkpoint(path / "last.pt", run)
    run.pseudo = latest["meta"]["pseudo"]
    del latest
    if (path.name in {"04", "08"}) != (run.pseudo is not None):
        raise ValueError("Не совпадает состав псевдометок")
    audit = _audit(run)
    evaluate_best(
        run, _loader(version, "test", settings), Policy(grid["best"]["threshold"]), audit=audit
    )


def _freeze(folder: Path) -> None:
    # Freeze all eight checkpoints before opening the test split.
    hashes = {}
    for i in range(1, 9):
        path = folder / f"{i:02d}"
        if _read(path / "status.json")["phase"] != "complete":
            raise ValueError(f"Не завершён {path.name}")
        hashes[path.name] = checkpoint_hash(path / "best.pt")
    frozen = folder / "frozen.json"
    if frozen.exists():
        if _read(frozen) != hashes:
            raise ValueError("Набор лучших снимков изменился")
    else:
        write_json(frozen, hashes)


def _outputs(path: Path) -> list[Path]:
    names = ["best_val.json", "test.json"]
    if path.name in {"04", "08"}:
        names.append("audit.json")
    return [path / name for name in names]


def _series(root: Path, folder: Path, version: Path, meta: dict, resume: bool) -> None:
    if resume:
        saved = _read(folder / "series.json")
        if saved != meta | {"starts": saved["starts"]}:
            raise ValueError("Изменены данные, окружение или настройки серии")
        meta = saved
    else:
        meta["starts"] = save_initial_weights(root, folder, meta["settings"]["seed"])
        write_json(folder / "series.json", meta)
    for i in (4, 8, 1, 2, 3, 5, 6, 7):
        path = folder / f"{i:02d}"
        if meta["device"] == "cuda":
            torch.cuda.reset_peak_memory_stats()
        try:
            run_experiment(root, version, path, meta)
        except EmptyPseudoError as error:
            write_json(
                path / "status.json",
                _read(path / "status.json") | dict(phase="needs_review", error=str(error)),
            )
            raise ValueError(f"Проверьте учителя {path.name}. Серия остановлена до test") from error
        gc.collect()
    _freeze(folder)
    for i in range(1, 9):
        path = folder / f"{i:02d}"
        if (path / "evaluation.json").exists():
            expected = _read(path / "evaluation.json")
            if expected != {file.name: checkpoint_hash(file) for file in _outputs(path)}:
                raise ValueError(f"Изменён test.json в {path}")
            continue
        print(f"Оценка best {i}/8", flush=True)
        _finalize(root, version, path, meta)
        write_json(
            path / "evaluation.json", {file.name: checkpoint_hash(file) for file in _outputs(path)}
        )
        gc.collect()


def _checksums(folder: Path) -> None:
    files = sorted(
        p for p in folder.rglob("*") if p.is_file() and p.name not in {".run.lock", "SHA256SUMS"}
    )
    lines = "".join(f"{checkpoint_hash(p)}  {p.relative_to(folder).as_posix()}\n" for p in files)
    write_bytes(folder / "SHA256SUMS", lines.encode())


def run_full(
    root: Path,
    version: Path,
    series: str,
    *,
    source: Path | None = None,
    resume: bool = False,
    check_only: bool = False,
) -> Path:
    """Check the GPU and data, then run or resume a series in its own directory."""
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", series):
        raise ValueError("Недопустимый ID серии")
    parent = root / "runs"
    parent.mkdir(exist_ok=True)
    folder = parent / series
    if folder.is_symlink() or folder.resolve().parent != parent.resolve():
        raise ValueError("Перенаправленный каталог серии")
    if not check_only and not resume and folder.exists():
        raise ValueError(f"Серия занята. Используйте resume --series {series}")
    if resume and not (folder / "series.json").is_file():
        raise ValueError("Серия для восстановления не найдена")
    hardware = _gpu()
    print(hardware, flush=True)
    if shutil.disk_usage(parent).free < 6 * 1024**3:
        raise ValueError("Для результатов нужно не менее 6 ГиБ")
    settings = tomllib.loads((root / "config.toml").read_text("utf8"))["full"]
    print(
        f"Профиль full · {settings['size']} × {settings['size']} · батч {settings['batch_size']}",
        flush=True,
    )
    torch.backends.cudnn.deterministic = True
    version = _version(root, version.resolve(), source, settings["seed"])
    if resume:
        print(f"Продолжение серии {folder}", flush=True)
    if check_only or not resume:
        benchmark = _preflight(root, version, settings, hardware)
        if check_only:
            import tempfile

            output = Path(tempfile.mkdtemp(dir=parent, prefix="benchmark-")) / "benchmark.json"
            write_json(output, benchmark)
            print(output)
            return output
        folder.mkdir()
        write_json(folder / "benchmark.json", benchmark)
    meta = dict(
        profile="full",
        device="cuda",
        hardware=hardware,
        data_id=version.name,
        data_hash=checkpoint_hash(version / "summary.json"),
        settings=settings,
    )
    with series_lock(folder):
        _series(root, folder, version, meta, resume)
    build_report(root, series)
    with series_lock(folder):
        if any(r["status"] != "complete" for r in collect(folder)[0]):
            raise ValueError("Сводка серии неполна")
        _checksums(folder)
    print(
        f"Отчёт {folder / 'report.md'}\n"
        f"Модели и журналы {folder}/01 … 08\n"
        f"Контрольные суммы {folder / 'SHA256SUMS'}"
    )
    return folder
