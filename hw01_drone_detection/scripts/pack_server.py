"""Pack the inputs for a training run on a separate machine."""

import argparse
import hashlib
import tarfile
import tempfile
from pathlib import Path

from tqdm import tqdm


def sha(path: Path) -> str:
    """Stream a file into a SHA-256 digest."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pack(root: Path, source: Path, output: Path) -> None:
    """Verify every archive member and refuse to replace an existing bundle."""
    if output.exists():
        raise FileExistsError(output)
    names = [
        "main.py",
        "README.md",
        "REPORT.md",
        "requirements.txt",
        "requirements-train.txt",
        "config.toml",
        "pyproject.toml",
        "uv.lock",
        ".python-version",
        "mkdocs.yml",
        "data/review.csv",
        "scripts/debian.sh",
    ]
    files = {name: root / name for name in names}
    patterns = (
        "hw1/**/*.py",
        "scripts/*.py",
        "tests/**/*.py",
        "docs/**/*.md",
        "docs/assets/*.svg",
        "results/*.csv",
        "results/*.svg",
        "results/examples.json",
    )
    for pattern in patterns:
        for path in sorted(root.glob(pattern)):
            files[path.relative_to(root).as_posix()] = path
    for name in ("train.zip", "val.zip", "test.zip"):
        files["data/raw/" + name] = source / name
    for name in ("yolo11n.pt", "fasterrcnn_mobilenet_v3_large_fpn-fb6a3cc7.pth"):
        files["weights/" + name] = root / "weights" / name
    uv = root / "dist/bootstrap/uv-x86_64-unknown-linux-gnu.tar.gz"
    if uv.exists():
        files[".tools/" + uv.name] = uv
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        archive = Path(tmp) / output.name
        with tarfile.open(archive, "w") as tar:
            for name, path in tqdm(files.items(), desc="Сборка", unit="файл"):
                if not path.is_file() or path.is_symlink():
                    raise ValueError(f"Неверный вход {path}")
                tar.add(path, arcname=f"dut-hw1/{name}", recursive=False)
        with tarfile.open(archive) as tar:
            for name, path in tqdm(files.items(), desc="Сверка", unit="файл"):
                with tar.extractfile(f"dut-hw1/{name}") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != sha(path):
                        raise ValueError(f"Ошибка копирования {name}")
        digest = sha(archive)
        archive.replace(output)
        output.with_suffix(output.suffix + ".sha256").write_text(
            f"{digest}  {output.name}\n", encoding="utf8", newline="\n"
        )
        print(output, digest)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=root / "data/raw")
    parser.add_argument("--output", type=Path, default=root / "dist/dut-hw1.tar")
    args = parser.parse_args()
    pack(root, args.source, args.output)
