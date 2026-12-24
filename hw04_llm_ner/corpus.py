"""Annotate the narrative with a glossary. No API calls or book downloads."""

import argparse
import hashlib
import json
import re
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from time import perf_counter

from ner import ROOT, Span, load_samples

BOOK_HASH = "19451fb59414a934f6c2f0b8b5c68e66dc04d9c337cce88bbb9c3ddc5386c3ed"
SPLIT = re.compile(r"(?<=[.!?…])\s+(?=[«–—-]|[A-ZА-ЯЁ])")
NOUN = r"(?:а|у|е|ом|ы|и|ов|ам|ами|ах)?"
SOFT = r"(?:а|у|ы|и|е|ой|ою|ам|ами|ах)"
ADJ = r"(?:ый|ой|ая|ые|ое|ого|ому|ом|ым|ыми|ых|ую)"


def forms(word: str) -> str:
    """Approximate Russian case endings for names in the glossary."""
    word = re.escape(word)
    if word.endswith(("ый", "ая", "ые", "ое")):
        return word[:-2] + ADJ
    if word.endswith("а"):
        return word[:-1] + SOFT
    if word.endswith(("ь", "й", "я")):
        return word[:-1] + "(?:ь|й|я|ю|ем|е|и|ей|ями|ях)"
    if word.endswith(("у", "о", "и", "ы", "е")):
        return word
    return word + NOUN


def names(items: list[str]) -> str:
    # Regex alternatives are tried in order. Prefer full names to aliases.
    return "|".join(
        " ".join(map(forms, item.split()))
        for item in sorted(items, key=len, reverse=True)
    )


def rules() -> dict[str, re.Pattern[str]]:
    people = (ROOT / "names.txt").read_text(encoding="utf8").splitlines()
    places = (ROOT / "places.txt").read_text(encoding="utf8").splitlines()
    races = (
        "эдур анди тисте к’елль яггут имасс форкрул ассейл нерек "
        "фараэд тартенал мекрос нахт элейнт бхока’рал фент дшек хирот "
        "меруд соллант бенед ден-рат"
    ).split()
    patterns = {
        "MAGIC": (
            r"(?:Куральд )?(?:Эмурланн|Галейн)"
            + NOUN
            + r"|(?:Старвальд )?Демелейн"
            + NOUN
            + r"|Омтоз Феллак"
            + NOUN
            + r"|(?:Пуст(?:ая|ой|ую) )?[Оо]бител(?:ь|и|ей|ью|ям|ях|ями)"
            + r"(?: (?:Азатов|Льда|Зверя|Дракона|Тени|Смерти|Мертвых))?"
            + r"|Седанс"
            + NOUN
            + r"|(?i:маги(?:я|и|ю|ей|ею)|колдовств[оауем]+"
            + r"|чародейств[оауем]+|заклинани(?:е|я|ю|ем|й|ями|ям|ях)"
            + r"|чар(?:ы|ам|ами|ах)?)"
        ),
        # Exclude the ethnonym that also matches a generated place form.
        "LOC": r"(?!Летери\b)(?:" + names(places) + ")",
        "RACE": r"тисте (?:анди|эдур)|т’лан имасс"
        + NOUN
        + r"|к’чейн че’маллей|форкрул ассейл"
        + NOUN
        + r"|летери(?:ец|йц(?:а|у|ем|е|ы|ев|ам|ами|ах)|йк(?:а|и|у|ой|е))?"
        + r"|короткохвост"
        + ADJ
        + "|"
        + names(races),
        "TITLE": r"(?:атри-)?пред"
        + SOFT
        + r"|сед(?:а|ы|у|е|ою)"
        + r"|(?:финадд|посланник|аквитор)"
        + NOUN
        + r"|королевск(?:ий|ого|ому|им|ом) вольник"
        + NOUN,
        "PER": names(people),
    }
    return {
        label: re.compile(
            r"(?<![\w’'-])(?:" + pattern + r")(?![\w’'-])",
            re.I if label in {"RACE", "TITLE"} else 0,
        )
        for label, pattern in patterns.items()
    }


PATTERNS = rules()


def annotate(text: str) -> list[Span]:
    candidates = []
    for label, pattern in PATTERNS.items():
        for match in pattern.finditer(text.replace("'", "’")):
            candidates.append((label, *match.span()))
    # Prefer the longest match starting at a position, e.g. a full name.
    spans = []
    for span in sorted(candidates, key=lambda s: (s[1], -s[2])):
        if not spans or spans[-1][2] <= span[1]:
            spans.append(span)
    return spans


def units(book: str) -> Iterator[tuple[str, str]]:
    """Keep the original line numbers so benchmark IDs remain stable."""
    lines = book.splitlines()
    for i in range(lines.index("Пролог") + 1, lines.index("Глоссарий")):
        line = lines[i].strip()
        if (
            not line
            or line.startswith(("Глава ", "Книга "))
            or line == "Эпилог"
        ):
            continue
        for j, text in enumerate(SPLIT.split(line)):
            yield f"{i + 1}.{j}", text


def build(path: Path) -> None:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != BOOK_HASH:
        raise ValueError("Expected the original book.txt from NLP homework 3")
    out = ROOT / "local"
    out.mkdir(exist_ok=True)
    reference = {row.id: row.text for row in load_samples()}
    counts: Counter[str] = Counter()
    size = empty = 0
    start = perf_counter()
    with (out / "silver.jsonl").open("w", encoding="utf8") as file:
        for key, text in units(raw.decode("utf-8-sig")):
            if key in reference and reference.pop(key) != text:
                raise ValueError(key)
            spans = annotate(text)
            counts.update(label for label, _, _ in spans)
            size += 1
            empty += not spans
            print(
                json.dumps(
                    dict(id=key, text=text, spans=spans), ensure_ascii=False
                ),
                file=file,
            )
    if reference:
        raise ValueError(f"Missing IDs: {list(reference)}")
    print(size, empty, dict(counts), round(perf_counter() - start, 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("book", type=Path)
    build(parser.parse_args().book)
