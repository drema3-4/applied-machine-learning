"""Fixed prompts and wire formats, with local batch indices starting at one."""

import json
import re
from collections.abc import Sequence

from corpus import annotate
from ner import Pair, Sample

EN = (
    "Extract entities from each numbered Russian sentence. PER: personal "
    "names including nicknames and named gods. LOC: named physical places "
    "and buildings. RACE: names of peoples or species, including "
    "individuals, no adjectives. MAGIC: magic, sorcery, spells, named "
    "magical realms, Holds (Обители) and Седанс. TITLE: only аквитор, "
    "атри-преда, преда, седа, финадд, посланник, королевский вольник. "
    "Include inflections. Copy the longest exact non-overlapping mentions. "
    "Separate titles from names. "
)
RU = (
    "Извлеки сущности из каждого пронумерованного русского предложения. "
    "PER: личные имена, включая прозвища и имена богов. LOC: названия "
    "физических мест и зданий. RACE: названия народов и видов, включая "
    "отдельных представителей, без прилагательных. MAGIC: магия, "
    "колдовство, заклинания, именованные магические миры, Обители и Седанс. "
    "TITLE: только аквитор, атри-преда, преда, седа, финадд, посланник, "
    "королевский вольник. Учитывай склонение. Копируй максимально полные "
    "непересекающиеся упоминания дословно. Отделяй звания от имён. "
)
FORMAT = (
    'Return only a JSON array of [sentence_number,"LABEL","verbatim '
    'mention"] triples. Skip empty sentences. No entities anywhere: [].'
)
FORMAT_RU = (
    'Верни только JSON-массив троек [номер_предложения,"МЕТКА","дословное '
    'упоминание"]. Пропускай пустые предложения. Если сущностей нигде нет, '
    "верни []."
)
COMPACT = (
    "Return only lines number|LABEL|exact mention, one per entity. Skip "
    "empty sentences. If none anywhere return -."
)
PONY = (
    "Take the simplest correct route. Reuse literal text, skip unnecessary "
    "work. Check each boundary once and stop as soon as the schema is "
    "satisfied. "
)
SHORT = (
    "Russian NER. PER names/aliases/gods. LOC named physical "
    "sites/buildings. RACE peoples/species incl. individuals, no "
    "adjectives. MAGIC magic/spells/realms/Обители/Седанс. TITLE only "
    "аквитор/атри-преда/преда/седа/финадд/посланник/королевский вольник. "
    "Inflections OK. Longest exact spans. No overlaps. Split title/name. "
)


def numbered(batch: Sequence[Sample]) -> str:
    return "\n".join(f"{i}. {row.text}" for i, row in enumerate(batch, 1))


def model_input(tag: str, batch: Sequence[Sample]) -> str:
    text = numbered(batch)
    if tag != "mini_hints":
        return text
    hints = [
        [i, label, row.text[a:b]]
        for i, row in enumerate(batch, 1)
        for label, a, b in annotate(row.text)
    ]
    return (
        text + "\nAutomatic dictionary suggestions (may be wrong or "
        "incomplete). Verify, correct and supplement them:\n"
        + json.dumps(hints, ensure_ascii=False)
    )


def example(rows: list[Sample]) -> str:
    train = {row.id: row for row in rows if row.split == "train"}
    batch = [train[k] for k in ("5203.0", "2147.3", "5083.0")]
    triples = [
        [i, *pair] for i, r in enumerate(batch, 1) for pair in r.entities
    ]
    return (
        "\nExample:\n"
        + numbered(batch)
        + "\n"
        + json.dumps(triples, ensure_ascii=False)
    )


def recover(text: str) -> list:
    """Recover only complete JSON triples from a broken outer array."""
    decoder = json.JSONDecoder()
    triples = []
    end = 0
    # Decode each triple independently when the outer array is broken.
    for hit in re.finditer(r"\[\s*\d", text):
        if hit.start() < end:
            continue
        try:
            item, stop = decoder.raw_decode(text, hit.start())
        except json.JSONDecodeError:
            continue
        if isinstance(item, list) and len(item) == 3:
            triples.append(item)
            end = stop
    return triples or [None]


def decode(
    output: str, size: int, compact: bool = False, repair: bool = False
) -> tuple[list[list[Pair]], int]:
    """Count malformed records as false positives."""
    text = output.strip()
    if text.startswith("```") and text.endswith("```"):
        text = text[3:-3].removeprefix("json").strip()
    if compact:
        items = (
            []
            if text == "-"
            else [
                [part.strip() for part in line.split("|", 2)]
                for line in text.splitlines()
            ]
        )
        if not text:
            items = [None]
    else:
        try:
            items = json.loads(text)
        except ValueError:
            items = recover(text) if repair else [None]
    result = [[] for _ in range(size)]
    errors = 0
    valid_ids = {str(i) for i in range(1, size + 1)}
    for item in items if isinstance(items, list) else [None]:
        if (
            not isinstance(item, list)
            or len(item) != 3
            or not all(isinstance(s, str) for s in item[1:])
            or str(item[0]) not in valid_ids
        ):
            errors += 1
            continue
        result[int(item[0]) - 1].append((item[1], item[2]))
    return result, errors
