"""Check forward and backward passes on the same DUT batch."""

import csv
import gc
import json
import logging
import tempfile
import time
from contextlib import closing
from pathlib import Path

import torch
import torchvision
from PIL import Image, ImageDraw
from tqdm import tqdm

from hw1.batches import Batch, build_loader, restore_boxes
from hw1.models import WEIGHTS, Prediction, build_detector
from hw1.weights import get_weights


def _plot(version: Path, batch: Batch, outputs: list[Prediction], path: Path) -> None:
    sheet = Image.new("RGB", (960, 600 * len(outputs)), "#12202e")
    draw = ImageDraw.Draw(sheet)
    for i, (key, target, geo, pred) in enumerate(
        zip(batch.keys, batch.targets, batch.geometries, outputs, strict=True)
    ):
        with Image.open(version / "images" / f"{key}.jpg") as raw:
            frame = raw.convert("RGB")
        frame.thumbnail((960, 560))
        y = i * 600
        x = (960 - frame.width) // 2
        sheet.paste(frame, (x, y + 32))
        draw.text(
            (10, y + 8),
            f"{key}    green: ground truth    orange: predictions ({len(pred.boxes)})",
            fill="white",
        )
        sx, sy = frame.width / geo.original_size[0], frame.height / geo.original_size[1]
        for rows, color in [(pred.boxes, "#ff7500"), (restore_boxes(target.boxes, geo), "#00ff60")]:
            for a, b, c, d in rows:
                draw.rectangle(
                    (x + a * sx, y + 32 + b * sy, x + c * sx, y + 32 + d * sy),
                    outline=color,
                    width=2,
                )
    sheet.save(path)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _check(
    name: str, root: Path, version: Path, batch: Batch, device: torch.device, out: Path
) -> dict:
    torch.manual_seed(42)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    detector = build_detector(name, get_weights(root / "weights", name))
    model = detector.model.to(device)
    groups = detector.parameter_groups()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(trainable, lr=1e-4)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    _sync(device)
    start = time.perf_counter()
    loss, parts = detector.loss(batch)
    _sync(device)
    forward = time.perf_counter() - start
    if loss.ndim != 0 or not loss.requires_grad or not torch.isfinite(loss):
        raise ValueError(f"{name}: ошибка loss")
    start = time.perf_counter()
    loss.backward()
    _sync(device)
    backward = time.perf_counter() - start
    norms = {}
    for key, params in groups.items():
        if key == "fixed":
            continue
        gradients = [p.grad.detach().norm() for p in params if p.grad is not None]
        if not gradients:
            raise ValueError(f"{name}: нет градиентов {key}")
        norm = torch.stack(gradients).norm()
        if not torch.isfinite(norm) or norm.item() == 0:
            raise ValueError(f"{name}: неверные градиенты {key}")
        norms[key] = norm.item()
    before = [p.detach().clone() for p in trainable]
    optimizer.step()
    changed = sum(not torch.equal(p, old) for p, old in zip(trainable, before, strict=True))
    if not changed or not torch.stack([p.isfinite().all() for p in trainable]).all():
        raise ValueError(f"{name}: ошибка шага оптимизатора")
    model.eval()
    outputs = detector.predict(batch)
    _plot(
        version,
        batch,
        outputs,
        out / ("yolo_predictions.png" if name == "yolo11n" else "faster_predictions.png"),
    )
    return {
        "loss": loss.item(),
        "parts": parts,
        "forward_ms": 1000 * forward,
        "backward_ms": 1000 * backward,
        "peak_mib": torch.cuda.max_memory_allocated(device) / 2**20
        if device.type == "cuda"
        else None,
        "parameters": sum(p.numel() for p in model.parameters()),
        "updated_tensors": changed,
        "gradient_norms": norms,
        "groups": {k: sum(p.numel() for p in v) for k, v in groups.items()},
        "detections": [len(row.boxes) for row in outputs],
        "transfer": detector.transfer,
        "weights_url": WEIGHTS[name][0],
        "sha256": WEIGHTS[name][1],
    }


def check_models(root: Path, version: Path, device_name: str) -> Path:
    """Run both adapters and save gradient norms and example predictions."""
    import ultralytics

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if device_name == "auto" else device_name
    )
    torchvision.ops.nms(
        torch.tensor([[0.0, 0.0, 1.0, 1.0]], device=device), torch.ones(1, device=device), 0.5
    )
    parent = root / "runs"
    parent.mkdir(exist_ok=True)
    out = parent / "check-models"
    try:
        out.mkdir()
    except FileExistsError:
        out = Path(tempfile.mkdtemp(prefix="check-models-", dir=parent))
    logger = logging.getLogger("hw1.check")
    logger.setLevel(logging.INFO)
    with closing(logging.FileHandler(out / "check.log", encoding="utf8")) as handler:
        logger.addHandler(handler)
        try:
            for size in (640, 512, 384):
                batch = next(
                    iter(build_loader(version, "train", size=(size, size), batch_size=2, seed=42))
                )
                if len(batch.keys) != 2:
                    raise ValueError("Для проверки нужны два кадра")
                report = {
                    "data_id": version.name,
                    "device": str(device),
                    "size": size,
                    "keys": batch.keys,
                    "torch": str(torch.__version__),
                    "torchvision": torchvision.__version__,
                    "ultralytics": ultralytics.__version__,
                    "cuda": torch.version.cuda,
                    "seed": 42,
                    "models": {},
                }
                logger.info("Устройство %s, размер %d, кадры %s", device, size, batch.keys)
                try:
                    for name in tqdm(WEIGHTS, desc="Проверка моделей", unit="модель"):
                        result = _check(name, root, version, batch, device, out)
                        report["models"][name] = result
                        logger.info("%s %s", name, result)
                        gc.collect()
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
                    break
                except torch.cuda.OutOfMemoryError:
                    logger.warning("Недостаточно памяти для размера %s", size)
                    if size == 384:
                        raise
                gc.collect()
                torch.cuda.empty_cache()
            with (out / "parameter_groups.csv").open("w", encoding="utf8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["model", "group", "parameters", "gradient_norm"])
                for name, result in report["models"].items():
                    for group, count in result["groups"].items():
                        writer.writerow([name, group, count, result["gradient_norms"].get(group)])
            data = json.dumps(report, indent=2, allow_nan=False)
            (out / "summary.json").write_text(data, encoding="utf8")
        except Exception:
            logger.exception("Проверка прервана")
            raise
        finally:
            logger.removeHandler(handler)
    return out
