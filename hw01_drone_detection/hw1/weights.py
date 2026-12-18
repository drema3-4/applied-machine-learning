"""COCO weight downloads and fingerprints of initialized detection models."""

import hashlib
import tempfile
from pathlib import Path
from urllib.request import urlopen

from torch import nn
from tqdm import tqdm

from hw1.models import WEIGHTS


def get_weights(root: Path, name: str) -> Path:
    """Fetch missing weights, verifying the download before publishing it."""
    url, digest = WEIGHTS[name]
    path = root / url.split("/")[-1]
    if path.exists():
        return path
    root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        target = Path(tmp) / path.name
        sha = hashlib.sha256()
        with (
            urlopen(url, timeout=90) as response,
            target.open("wb") as stream,
            tqdm(
                total=int(response.headers.get("Content-Length", 0)),
                unit="B",
                unit_scale=True,
                desc=name,
            ) as progress,
        ):
            while chunk := response.read(1024 * 1024):
                stream.write(chunk)
                sha.update(chunk)
                progress.update(len(chunk))
        if sha.hexdigest() != digest:
            raise ValueError(f"Ошибка загрузки весов {name}")
        target.replace(path)
    return path


def model_fingerprint(model: nn.Module) -> str:
    """Hash the initialized model, including its newly created output layers."""
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()
