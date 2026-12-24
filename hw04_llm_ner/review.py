"""Build a standalone test editor or validate and merge the exported file."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from ner import ROOT, load_samples


def build() -> None:
    samples = [asdict(r) for r in load_samples() if r.split == "test"]
    template = (ROOT / "editor.html").read_text(encoding="utf-8")
    page = template.replace(
        "/*DATA*/[]",
        json.dumps(samples, ensure_ascii=False).replace("</", "<\\/"),
    )
    (ROOT / "review.html").write_text(page, encoding="utf8")


def merge(path: Path) -> None:
    original = load_samples()
    edited = json.loads(path.read_text(encoding="utf-8-sig"))
    expected = [r.id for r in original if r.split == "test"]
    if [r["id"] for r in edited] != expected or not all(
        r.get("checked") is True for r in edited
    ):
        raise ValueError(
            "Check every test row and export in the original order."
        )
    changes = {r["id"]: r["entities"] for r in edited}
    out = ROOT / "reviewed.jsonl"
    content = []
    for row in original:
        data = asdict(row)
        if row.split == "test":
            data["entities"] = changes[row.id]
        content.append(json.dumps(data, ensure_ascii=False))
    temp = ROOT / "reviewed.tmp"
    try:
        temp.write_text("\n".join(content) + "\n", encoding="utf8")
        load_samples(temp)
        temp.replace(out)
    finally:
        temp.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--merge", type=Path)
    args = parser.parse_args()
    if args.merge:
        merge(args.merge)
    else:
        build()
