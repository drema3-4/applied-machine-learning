"""Run frozen DUT checkpoints on the test manifest for paired error analysis."""

import argparse
import hashlib
import io
import json
from pathlib import Path

import torch
from tqdm import tqdm

from hw1.batches import build_loader
from hw1.models import WEIGHTS, Detector, build_detector
from hw1.pseudo import checkpoint_hash


def load_detector(folder: Path, weights: Path, digest: str, device: str) -> Detector:
    """Load weights for inference only. Training resume requires the original code."""
    data = (folder / "best.pt").read_bytes()
    if (
        hashlib.sha256(data).hexdigest() != digest
        or hashlib.sha256(data[:-32]).digest() != data[-32:]
    ):
        raise ValueError(f"Invalid checkpoint for {folder.name}")
    snapshot = torch.load(io.BytesIO(data[:-32]), map_location="cpu", weights_only=True)
    identity = snapshot["identity"]
    test = json.loads((folder / "test.json").read_text("utf8"))
    if (
        identity["run"] != folder.name
        or test["best_step"] != snapshot["step"]
        or identity["model"] != test["model"]
        or identity["settings"]["size"] != 640
    ):
        raise ValueError(f"Unexpected run or step in {folder}")
    name = identity["model"]
    detector = build_detector(name, weights / WEIGHTS[name][0].split("/")[-1])
    detector.model.load_state_dict(snapshot["model"], strict=True)
    detector.model.to(device).eval()
    return detector


def predict(series: Path, version: Path, weights: Path, output: Path, device: str) -> None:
    """Keep predictions in original pixels, before the validation-selected cutoff."""
    frozen = json.loads((series / "frozen.json").read_text("utf8"))
    summary = json.loads((version / "summary.json").read_text("utf8"))
    manifest = "manifests/test.jsonl"
    if checkpoint_hash(version / manifest) != summary["checksums"][manifest]:
        raise ValueError("Unexpected test manifest")
    output.mkdir(parents=True, exist_ok=True)
    loader = build_loader(version, "test", size=(640, 640), batch_size=16)
    for run in ("03", "05", "06"):
        detector = load_detector(series / run, weights, frozen[run], device)
        with (output / f"{run}.jsonl").open("w", encoding="utf8") as file:
            for batch in tqdm(loader, desc=f"Test {run}", unit="batch", mininterval=5):
                for key, pred in zip(batch.keys, detector.predict(batch), strict=True):
                    row = dict(key=key, boxes=pred.boxes.tolist(), scores=pred.scores.tolist())
                    file.write(json.dumps(row, allow_nan=False) + "\n")
        del detector


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", type=Path, required=True)
    parser.add_argument("--version", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    parser.add_argument("--output", type=Path, default=Path("runs/predictions"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    predict(args.series, args.version, args.weights, args.output, args.device)
