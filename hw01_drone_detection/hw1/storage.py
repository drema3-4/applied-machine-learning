"""Atomic writes and exclusive access to a series directory."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


@contextmanager
def series_lock(folder: Path) -> Iterator[None]:
    """Hold an OS file lock until the writer exits."""
    with (folder / ".run.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise ValueError(f"Серия уже открыта для записи: {folder.name}") from error
        yield


def write_bytes(path: Path, data: bytes) -> None:
    """Flush and check a temporary file before replacing the destination."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp) / path.name
        with staged.open("wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        if hashlib.sha256(staged.read_bytes()).hexdigest() != hashlib.sha256(data).hexdigest():
            raise OSError("Ошибка записи контрольного файла")
        staged.replace(path)


def write_json(path: Path, data: dict) -> None:
    """Replace a JSON file only after verifying the staged bytes."""
    write_bytes(path, json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False).encode())
