"""Run fixed experiments, GEPA, or a fresh time-of-day replication."""

import argparse
import json
import random
from collections.abc import Sequence
from pathlib import Path

import gepa
from gepa.adapters.default_adapter.default_adapter import (
    ChatMessage,
    DefaultDataInst,
    EvaluationResult,
)

from cascade import run_cascade
from ner import ROOT, Counts, Sample, load_samples, score
from polza import (
    ASTRA,
    GEMINI,
    GPT,
    MAX,
    MINI,
    NANO,
    QWEN,
    REASONING,
    SONNET,
    Client,
)
from prompts import (
    COMPACT,
    EN,
    FORMAT,
    FORMAT_RU,
    PONY,
    RU,
    SHORT,
    decode,
    example,
    model_input,
    numbered,
)

BATCH = 4
EXTRA = {
    "gpt41": GPT,
    "astra": ASTRA,
    "sonnet": SONNET,
    "qwen4": MAX,
    "gemini": GEMINI,
    "mini_hints": MINI,
}


def new_models() -> dict[str, tuple[str, str, int]]:
    return {tag: (model, EN + FORMAT, BATCH) for tag, model in EXTRA.items()}


def token_cap(model: str) -> int:
    return 2048 if model in REASONING else 512


def groups(
    rows: list[Sample], split: str, size: int = BATCH
) -> list[list[Sample]]:
    subset = [row for row in rows if row.split == split]
    return [subset[i : i + size] for i in range(0, len(subset), size)]


def variants(rows: list[Sample]) -> dict[str, tuple[str, str, int]]:
    return {
        "ru": (NANO, RU + FORMAT_RU, BATCH),
        "en": (NANO, EN + FORMAT, BATCH),
        "pony": (NANO, PONY + EN + FORMAT, BATCH),
        "short": (NANO, SHORT + FORMAT, BATCH),
        "compact": (NANO, EN + COMPACT, BATCH),
        "few": (NANO, EN + FORMAT + example(rows), BATCH),
        "single": (NANO, EN + FORMAT, 1),
        "qwen": (QWEN, EN + FORMAT, BATCH),
        "mini": (MINI, EN + FORMAT, BATCH),
    }


def run_test(
    client: Client,
    rows: list[Sample],
    configs: dict[str, tuple[str, str, int]],
) -> None:
    # Block by text to distribute provider drift over the prompt variants.
    rng = random.Random(42)
    for i, block in enumerate(groups(rows, "test")):
        order = list(configs.items())
        rng.shuffle(order)
        for tag, (model, prompt, size) in order:
            for j in range(0, len(block), size):
                index = (i * BATCH + j) // size
                client.complete(
                    f"{tag}/{index}",
                    model,
                    prompt,
                    model_input(tag, block[j : j + size]),
                    token_cap(model),
                )


def tune(client: Client, rows: list[Sample]) -> None:
    """Optimize on train batches and select by mean F1 on dev batches."""
    data = {
        numbered(batch): batch
        for split in ("train", "dev")
        for batch in groups(rows, split)
    }

    def samples(split: str) -> list[DefaultDataInst]:
        # Keep gold labels in the evaluator, outside the task prompt.
        return [
            DefaultDataInst(input=key, additional_context={}, answer="")
            for key, batch in data.items()
            if batch[0].split == split
        ]

    def evaluate(item: DefaultDataInst, response: str) -> EvaluationResult:
        batch = data[item["input"]]
        predictions, bad = decode(response, len(batch))
        total = Counts(fp=bad)
        for row, pred in zip(batch, predictions, strict=True):
            total += score(row, pred)
        target = [
            [i, *pair]
            for i, row in enumerate(batch, 1)
            for pair in row.entities
        ]
        expected = json.dumps(target, ensure_ascii=False)
        feedback = (
            f"TP {total.tp}, FP {total.fp}, FN {total.fn}. "
            f"Expected: {expected}"
        )
        return EvaluationResult(total.f1, feedback)

    def task(messages: Sequence[ChatMessage]) -> str:
        return client.complete(
            "tune/task", NANO, messages[0]["content"], messages[1]["content"]
        )

    def reflect(prompt: str) -> str:
        # The reflection model revises instructions from training errors.
        return client.complete(
            "tune/reflect",
            MINI,
            "Optimize the English NER prompt. Preserve the exact "
            "JSON contract and label set. "
            "Aim for under 150 words, no example answer lists. "
            "Return a single fenced prompt.",
            prompt,
            650,
        )

    result = gepa.optimize(
        seed_candidate={"instruction": EN + FORMAT},
        trainset=samples("train"),
        valset=samples("dev"),
        task_lm=task,
        evaluator=evaluate,
        reflection_lm=reflect,
        reflection_minibatch_size=2,
        max_metric_calls=36,
        seed=42,
        skip_perfect_score=False,
    )
    summary = dict(
        candidates=result.candidates,
        scores=result.val_aggregate_scores,
        best=result.best_idx,
        evaluations=result.total_metric_calls,
    )
    (client.path.parent / "gepa.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def best_prompt(directory: Path) -> str:
    result = json.loads((directory / "gepa.json").read_text(encoding="utf8"))
    return result["candidates"][result["best"]]["instruction"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=[
            "base",
            "tune",
            "gepa",
            "early",
            "late",
            "cascade",
            "strong",
            *EXTRA,
        ],
    )
    parser.add_argument("--limit", type=float, required=True)
    parser.add_argument("--env", type=Path, default=ROOT / ".env")
    parser.add_argument("--run", type=Path, default=ROOT / "local" / "repeat")
    args = parser.parse_args()
    args.run.mkdir(parents=True, exist_ok=True)
    client = Client(args.run / "calls.jsonl", args.limit, args.env)
    rows = load_samples()
    if args.stage == "base":
        run_test(client, rows, variants(rows))
    elif args.stage == "strong":
        run_test(client, rows, new_models())
    elif args.stage in EXTRA:
        run_test(client, rows, {args.stage: new_models()[args.stage]})
    elif args.stage == "cascade":
        run_cascade(client, rows)
    elif args.stage == "tune":
        tune(client, rows)
    elif args.stage == "gepa":
        best = best_prompt(args.run)
        run_test(client, rows, {"gepa": (NANO, best, BATCH)})
    else:
        run_test(client, rows, {args.stage: (NANO, EN + FORMAT, BATCH)})


if __name__ == "__main__":
    main()
