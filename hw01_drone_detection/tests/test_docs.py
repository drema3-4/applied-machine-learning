"""Check documentation links and API references without training data."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.slow
@pytest.mark.parametrize(
    ("addition", "error"),
    [
        ("", None),
        ("[ссылка](data.md#absent-anchor)", "absent-anchor"),
        ("::: hw1.metrics.nonexistent_function", "nonexistent_function"),
    ],
)
def test_strict_docs(tmp_path: Path, addition: str, error: str | None) -> None:
    for name in ("main.py", "mkdocs.yml"):
        shutil.copyfile(ROOT / name, tmp_path / name)
    shutil.copytree(ROOT / "docs", tmp_path / "docs")
    shutil.copytree(ROOT / "hw1", tmp_path / "hw1", ignore=shutil.ignore_patterns("__pycache__"))
    with (tmp_path / "docs/index.md").open("a", encoding="utf8") as file:
        file.write("\n\n" + addition + "\n")
    result = subprocess.run(
        [sys.executable, "-X", "utf8", "-m", "mkdocs", "build", "--strict"],
        cwd=tmp_path,
        capture_output=True,
        encoding="utf8",
        timeout=90,
        check=False,
    )
    output = result.stdout + result.stderr
    if error:
        assert result.returncode != 0 and error in output, output
    else:
        assert result.returncode == 0, output
        assert "hw1.metrics.evaluate" in (tmp_path / "site/api/index.html").read_text("utf8")
    assert all(not (tmp_path / name).exists() for name in ("runs", "weights", "data"))
