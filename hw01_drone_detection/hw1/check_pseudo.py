"""Exercise the transition from manual labels to a mixed batch."""

from __future__ import annotations

import gc
import json
import tempfile
import tomllib
from itertools import islice
from pathlib import Path

import torch
from tqdm import tqdm

from hw1.batches import build_loader, collate_samples
from hw1.calibration import calibrate_threshold, refresh_batch_norm
from hw1.config import build_stages
from hw1.models import build_detector
from hw1.pseudo import (
    RUN_MODELS,
    EmptyPseudoError,
    Policy,
    checkpoint_hash,
    generate_pseudo,
)
from hw1.results import (
    RunState,
    append_metrics,
    restore_checkpoint,
    save_checkpoint,
)
from hw1.storage import series_lock, write_json
from hw1.train import start_training, train_step
from hw1.weights import get_weights


def _run(
    root: Path, version: Path, device: torch.device | str, settings: dict, folder: Path, run_id: str
) -> dict:
    name = RUN_MODELS[run_id]
    seed = settings["seed"]
    torch.manual_seed(seed)
    weights = get_weights(root / "weights", name)
    detector = build_detector(name, weights)
    detector.model.to(device)
    groups = tuple(k for k in detector.parameter_groups() if k != "fixed")
    stages = build_stages(
        groups, settings["end_steps"][name], settings["initial_lr"], settings["lr_factor"]
    )
    state = start_training(detector, stages)
    kwargs = dict(size=(settings["size"],) * 2, batch_size=settings["batch_size"], seed=seed)
    train = build_loader(version, "train", flip_probability=0.5, **kwargs)
    steps = stages[-2].end_step
    if stages[-1].end_step != steps + 1 or settings["batch_size"] < 2:
        raise ValueError("Для проверки требуется один смешанный шаг и батч от двух кадров")
    if steps > len(train):
        raise ValueError("Для локальной проверки достаточно одного прохода train")
    output = folder / run_id
    run = RunState(output, version, state, settings, weights)
    if (output / "last.pt").exists():
        restore_checkpoint(output / "last.pt", run)
    else:
        write_json(output / "config.json", run.identity())
        save_checkpoint(run)
    if run.phase == "complete":
        return run.extra
    if run.phase == "train":
        for batch in tqdm(
            islice(train.iter_from(run.position), steps - state.global_step),
            initial=state.global_step,
            total=steps,
            desc=f"Учитель {name}",
            unit="шаг",
            mininterval=5,
        ):
            last = train_step(batch, state)
            run.position += 1
            run.extra["last_manual"] = last
            append_metrics(run, "train", last | {"keys": batch.keys})
            if (
                state.global_step % settings["checkpoint_interval"] == 0
                or state.global_step == state.current.end_step
            ):
                save_checkpoint(run)
        refreshed = refresh_batch_norm(
            detector, build_loader(version, "train", **kwargs), settings["bn_batches"]
        )
        val = calibrate_threshold(
            detector,
            build_loader(version, "val", **kwargs),
            settings["val_batches"],
            settings["thresholds"],
        )
        run.extra.update(bn_refreshed=refreshed, run_id=run_id, model=name, validation=val)
        append_metrics(run, "calibration", val["best"])
        run.phase = "generate"
        save_checkpoint(run)
    report = run.extra
    val = report["validation"]
    threshold = val["best"]["threshold"]
    if not val["best"]["tp"]:
        return report | {"status": "needs_review", "reason": "Нет совпадений на val"}
    if run.phase == "generate":
        # After an interruption, repeat prediction from the calibrated snapshot.
        with tempfile.TemporaryDirectory(dir=output) as temp:
            staging = Path(temp) / run_id
            try:
                info = generate_pseudo(
                    detector,
                    build_loader(version, "predict", **kwargs),
                    Policy(run_id, threshold),
                    staging,
                )
            except EmptyPseudoError as exc:
                for file in ("teacher.pt", "needs_review.json"):
                    (staging / file).replace(output / file)
                return report | {"status": "needs_review", "reason": str(exc)}
            for file in ("teacher.pt", "pseudo.jsonl"):
                (staging / file).replace(output / file)
        run.pseudo = {
            "teacher": info["checkpoint_sha256"],
            "manifest": checkpoint_hash(output / "pseudo.jsonl"),
            "threshold": threshold,
        }
        report["manifest"] = info
        run.phase = "mixed"
        run.pass_index = 1
        run.position = 0
        append_metrics(run, "pseudo", info)
        save_checkpoint(run)
    targets = run.pseudo_targets()
    info = report["manifest"]
    mixed = build_loader(
        version, "train", pseudo_targets=targets, flip_probability=0.5, pass_index=1, **kwargs
    )
    # Include a manual example even when the teacher accepted just one frame.
    ds = mixed.dataset
    samples = [ds[i] for i in range(settings["batch_size"] - 1)] + [ds[len(train.dataset)]]
    if [sample.target.source for sample in samples] != ["manual"] * (len(samples) - 1) + ["pseudo"]:
        raise ValueError("Ошибка смешанного батча")
    active = list(detector.model.parameters())
    before = [p.detach().clone() for p in active]
    event = train_step(collate_samples(samples), state)
    event["changed_tensors"] = sum(
        not torch.equal(p, old) for p, old in zip(active, before, strict=True)
    )
    if not event["changed_tensors"]:
        raise RuntimeError("После смешанного шага веса остались прежними")
    if not event["updated"] or event["step"] != steps + 1:
        raise RuntimeError("Не выполнено обновление по смешанному батчу")
    run.extra = report | {
        "status": "ok",
        "manifest": info,
        "mixed_size": len(ds),
        "mixed_keys": [s.key for s in samples],
        "mixed_step": event,
    }

    run.phase = "complete"
    run.position = 1
    append_metrics(run, "train", event | {"keys": run.extra["mixed_keys"]})
    save_checkpoint(run)
    return run.extra


def check_pseudo(
    root: Path, version: Path, device_name: str, *, folder: Path | None = None
) -> Path:
    """Check both teachers and record why any selection was empty."""
    settings = tomllib.loads((root / "config.toml").read_text("utf8"))["check_pseudo"]
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if device_name == "auto" else device_name
    )
    parent = root / "runs"
    parent.mkdir(exist_ok=True)
    if folder is None:
        folder = Path(tempfile.mkdtemp(dir=parent, prefix="check-pseudo-"))
        write_json(
            folder / "series.json",
            dict(
                profile="check_pseudo", settings=settings, device=str(device), data_id=version.name
            ),
        )
    elif json.loads((folder / "series.json").read_text("utf8"))["settings"] != settings:
        raise ValueError("Изменены настройки серии")
    print(folder, flush=True)
    report = {"settings": settings, "device": str(device), "data_id": version.name, "runs": {}}
    with series_lock(folder):
        for run_id in RUN_MODELS:
            report["runs"][run_id] = _run(root, version, device, settings, folder, run_id)
            write_json(folder / "summary.json", report)
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
    if any(row["status"] != "ok" for row in report["runs"].values()):
        raise EmptyPseudoError(f"Требуется разбор результатов: {folder}")
    return folder
