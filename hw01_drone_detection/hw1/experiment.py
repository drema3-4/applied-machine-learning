"""Shared training loop for one detector and one scenario."""

from __future__ import annotations

import json
import random
import tempfile
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from hw1.batches import Batch, build_loader, collate_samples
from hw1.calibration import calibrate_threshold, refresh_batch_norm
from hw1.config import build_stages
from hw1.metrics import Policy, evaluate_loader
from hw1.models import build_detector
from hw1.pseudo import EmptyPseudoError, checkpoint_hash, generate_pseudo
from hw1.pseudo import Policy as PseudoPolicy
from hw1.report import MODELS
from hw1.results import (
    RunState,
    append_metrics,
    record_validation,
    restore_checkpoint,
    save_checkpoint,
)
from hw1.storage import write_json
from hw1.train import start_training, train_step
from hw1.weights import get_weights, model_fingerprint


def seed_generators(seed: int) -> None:
    """Reset all three random generators before constructing a detector."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def save_initial_weights(root: Path, series: Path, seed: int) -> dict[str, str]:
    """Save one common starting state for all four runs of each detector."""
    starts = {}
    for name in MODELS:
        seed_generators(seed)
        detector = build_detector(name, get_weights(root / "weights", name))
        torch.save(detector.model.state_dict(), series / f"{name}.pt")
        starts[name] = model_fingerprint(detector.model)
    return starts


def _label_pool(run: RunState, loader_options: dict, threshold: float) -> None:
    """Commit the manifest before saving the cursor for the first mixed batch."""
    folder = run.folder
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        output = Path(temp) / folder.name
        try:
            info = generate_pseudo(
                run.training.detector,
                build_loader(run.version, "predict", **loader_options),
                PseudoPolicy(folder.name, threshold),
                output,
            )
        except EmptyPseudoError:
            for name in ("teacher.pt", "needs_review.json"):
                (output / name).replace(folder / name)
            raise
        for name in ("teacher.pt", "pseudo.jsonl"):
            (output / name).replace(folder / name)
    run.pseudo = {
        "teacher": info["checkpoint_sha256"],
        "manifest": checkpoint_hash(folder / "pseudo.jsonl"),
        "threshold": threshold,
    }
    run.phase = "mixed"
    run.pass_index += 1
    run.position = 0
    append_metrics(run, "pseudo", info)
    save_checkpoint(run)


def _batches(run: RunState, loader_options: dict, flip: float) -> Iterator[Batch]:
    """Yield full batches from the saved cursor, with one teacher frame in mixed mode."""
    targets = run.pseudo_targets()
    while True:
        loader = build_loader(
            run.version,
            "train",
            pass_index=run.pass_index,
            flip_probability=flip,
            pseudo_targets=targets,
            **loader_options,
        )
        if targets:
            # Reserve one slot per mixed batch for the teacher.
            dataset = loader.dataset
            manual_count = len(dataset) - len(targets)
            manual_ids = list(range(manual_count))
            rng = random.Random(f"{dataset.seed}:{run.pass_index}")
            rng.shuffle(manual_ids)
            pseudo_ids = list(range(manual_count, len(dataset)))
            rng.shuffle(pseudo_ids)
            manual_per_batch = loader.batch_size - 1
            for batch_index in range(run.position, manual_count // manual_per_batch):
                start = batch_index * manual_per_batch
                indices = manual_ids[start : start + manual_per_batch]
                indices.append(pseudo_ids[batch_index % len(pseudo_ids)])
                yield collate_samples([dataset[index] for index in indices])
        else:
            for batch in loader.iter_from(run.position):
                # Drop partial batches to keep the update budget comparable.
                if len(batch.keys) == loader.batch_size:
                    yield batch
        run.pass_index += 1
        run.position = 0


def create_run(root: Path, version: Path, folder: Path, meta: dict) -> RunState:
    """Build a fresh optimizer and load the common initial weights for the scenario."""
    settings = meta["settings"]

    # Runs 01–04 and 05–08 use the same four scenarios in the same order.
    model_index, scenario = divmod(int(folder.name) - 1, 4)
    name = MODELS[model_index]
    seed = settings["seed"]
    ends = settings["end_steps"][name]
    teacher_step = settings["teacher_step"][name]
    if not ends[-2] < teacher_step < ends[-1]:
        raise ValueError("Шаг учителя должен находиться внутри последней ступени")

    seed_generators(seed)
    weights = get_weights(root / "weights", name)
    detector = build_detector(name, weights)
    detector.model.load_state_dict(
        torch.load(folder.parent / f"{name}.pt", map_location="cpu", weights_only=True)
    )
    start = model_fingerprint(detector.model)
    if start != meta["starts"][name]:
        raise ValueError("Изменены стартовые веса")
    detector.model.to(meta["device"])

    groups = tuple(k for k in detector.parameter_groups() if k != "fixed")
    stages = build_stages(
        groups, ends, settings["initial_lr"], settings["lr_factor"], baseline=scenario == 0
    )
    state = start_training(detector, stages)
    flip = 0.5 if scenario >= 2 else 0.0
    effective = dict(settings, initial_hash=start, flip_probability=flip, use_pseudo=scenario == 3)
    return RunState(folder, version, state, effective, weights)


def run_experiment(root: Path, version: Path, folder: Path, meta: dict) -> None:
    """Train one scenario, resuming from the last committed batch when available."""
    print(f"Запуск {folder.name} · {meta['profile']}", flush=True)
    run = create_run(root, version, folder, meta)
    state = run.training
    detector = state.detector
    name = detector.name
    settings = run.settings
    ends = settings["end_steps"][name]
    threshold = settings["threshold"][name]
    teacher_step = settings["teacher_step"][name]
    flip = settings["flip_probability"]
    full = meta["profile"] == "full"
    loader_options = dict(
        size=(settings["size"],) * 2, batch_size=settings["batch_size"], seed=settings["seed"]
    )
    val = build_loader(version, "val", **loader_options)

    last = folder / "last.pt"
    if last.exists():
        restore_checkpoint(last, run)
    else:
        write_json(folder / "config.json", run.identity())
        save_checkpoint(run)
    if run.phase == "complete":
        # A crash can leave status.json one write behind last.pt.
        status = folder / "status.json"
        if not status.exists() or json.loads(status.read_text("utf8")).get("phase") != "complete":
            write_json(
                status, dict(phase="complete", step=state.global_step, stage=state.current.name)
            )
        return

    batches = _batches(run, loader_options, flip)
    with tqdm(
        total=ends[-1],
        initial=state.global_step,
        desc=f"ID {folder.name} · {name}",
        unit="шаг",
        mininterval=5,
    ) as bar:
        while state.global_step < ends[-1]:
            if settings["use_pseudo"] and state.global_step == teacher_step and run.pseudo is None:
                selected = threshold
                if full:
                    # Threshold selection uses validation labels only.
                    calibration = calibrate_threshold(
                        detector, val, len(val), settings["thresholds"]
                    )
                    write_json(folder / "teacher_val.json", calibration)
                    if not calibration["best"]["tp"]:
                        raise EmptyPseudoError("У учителя нет совпадений на val")
                    selected = calibration["best"]["threshold"]
                    append_metrics(run, "calibration", calibration["best"])
                _label_pool(run, loader_options, selected)
                batches = _batches(run, loader_options, flip)

            batch = next(batches)
            event = train_step(batch, state)
            run.position += 1
            sources = [t.source for t in batch.targets]
            if not event["updated"] or ("pseudo" in sources) != (run.phase == "mixed"):
                raise RuntimeError("Неверный шаг или состав батча")
            append_metrics(
                run,
                "train",
                event | dict(keys=batch.keys, sources=sources, pass_index=run.pass_index),
            )
            step = state.global_step
            bar.set_postfix(stage=event["stage"], loss=round(event["loss"], 4), refresh=False)
            bar.update()

            if (
                step in ends
                or step == teacher_step
                or (full and step % settings["validation_interval"] == 0)
            ):
                if step == ends[-2]:
                    refresh_batch_norm(
                        detector,
                        build_loader(version, "train", **loader_options),
                        settings["bn_batches"],
                    )
                scores = evaluate_loader(detector, val, Policy(threshold))
                append_metrics(run, "validation_scores", scores)
                record_validation(run, scores["map50_95"])
                tqdm.write(
                    f"{folder.name} · {step} · {event['stage']} · val mAP {scores['map50_95']:.5f}"
                )
            elif step % settings["checkpoint_interval"] == 0:
                save_checkpoint(run)

    if settings["use_pseudo"] and not run.pseudo:
        raise ValueError("Не пройдена смешанная ступень")
    run.phase = "complete"
    save_checkpoint(run)
