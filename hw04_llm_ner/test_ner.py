"""Offline regression tests. No API credentials required."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from analyze import (
    IncompleteRun,
    Prediction,
    bootstrap,
    diagnose,
    majority,
    predictions,
    stage_costs,
    usage,
)
from cascade import combine, selected
from corpus import annotate
from experiment import groups, new_models, variants
from ner import RESULTS, Counts, Sample, load_samples, locate, score
from polza import NANO, Client, read_log, request_data
from prompts import decode, example, model_input, numbered


class BenchmarkTests(unittest.TestCase):
    def setUp(self) -> None:
        self.rows = load_samples()

    def test_equal_task_and_blind_hints(self) -> None:
        _, prompt, size = variants(self.rows)["mini"]
        row = Sample("x", "test", "Седа Куру Кван.", ())
        for tag, (_, system, batch) in new_models().items():
            self.assertEqual((system, batch), (prompt, size))
            text = model_input(tag, [row])
            if tag == "mini_hints":
                self.assertIn('[1, "TITLE", "Седа"]', text)
            else:
                self.assertEqual(text, numbered([row]))

    def test_vote(self) -> None:
        row = Sample("x", "test", "Седа Куру Кван.", ())
        a = ("TITLE", "Седа")
        b = ("PER", "Куру Кван")
        c = ("LOC", "Неизвестный")
        ballots = [
            Prediction([a, a, b, c]),
            Prediction([a, b, c]),
            Prediction([b, c]),
            Prediction([]),
            Prediction([]),
        ]
        self.assertEqual(majority(row, ballots).entities, [b])

    def test_missed_mentions(self) -> None:
        gold = (("TITLE", "Седа"), ("PER", "Куру Кван"), ("LOC", "Трейт"))
        row = Sample("x", "test", "Седа Куру Кван покинул Трейт.", gold)
        pred = {"x": Prediction([("PER", "Седа"), ("PER", "Куру")])}
        result = diagnose([row], pred, {"x": Prediction([])})
        self.assertEqual(result["wrong_type"], 1)
        self.assertEqual(result["boundary"], 1)
        self.assertEqual(result["missing"], 1)

    def test_splits(self) -> None:
        subsets = [groups(self.rows, s) for s in ("train", "dev", "test")]
        self.assertEqual(list(map(len, subsets)), [4, 4, 12])
        self.assertEqual(
            sum(len(r.entities) for r in self.rows if r.split == "test"), 63
        )
        for row in self.rows:
            if row.split != "train":
                self.assertNotIn(row.text, example(self.rows))

    def test_no_gold_in_inference(self) -> None:
        batch = groups(self.rows, "test")[0]
        self.assertEqual(
            numbered(batch).splitlines()[0], "1. " + batch[0].text
        )
        self.assertFalse(
            any('["PER"' in r for r in numbered(batch).splitlines())
        )

    def test_exact_unicode(self) -> None:
        self.assertEqual(
            locate("– К’елль ушёл.", "RACE", "К’елль"), ("RACE", 2, 8)
        )
        for text, part in (
            ("Летераса", "Летер"),
            ("атри-преда", "преда"),
            ("Фир и Фир", "Фир"),
        ):
            with self.assertRaises(ValueError):
                locate(text, "PER", part)

    def test_duplicate_invalid_and_wrong_label(self) -> None:
        row = Sample(
            "id",
            "test",
            "Трулл Сэнгар в Трейте.",
            (("PER", "Трулл Сэнгар"), ("LOC", "Трейте")),
        )
        pred = [
            ("PER", "Трулл Сэнгар"),
            ("PER", "Трулл Сэнгар"),
            ("PER", "Трейте"),
            ("LOC", "Трейт"),
            ("PER", "Трулл"),
        ]
        self.assertEqual(score(row, pred), Counts(1, 4, 1))
        self.assertEqual(score(row, pred, "LOC"), Counts(0, 1, 1))
        self.assertAlmostEqual(score(row, pred).f1, 2 / 7)

    def test_empty(self) -> None:
        self.assertEqual(Counts().f1, 1)
        self.assertEqual(Counts(fn=1).f1, 0)
        self.assertEqual(Counts(fp=1).f1, 0)
        self.assertEqual(decode("[]", 2), ([[], []], 0))
        self.assertEqual(decode("-", 1, True), ([[]], 0))

    def test_parser(self) -> None:
        expected = ([[("PER", "Майен")], []], 1)
        self.assertEqual(
            decode('[[1,"PER","Майен"],[3,"LOC","Летер"]]', 2), expected
        )
        self.assertEqual(decode("1|PER|Майен  \ntext", 2, True), expected)
        for raw in ("", "[]]", '{"id":1}', "[null]"):
            self.assertEqual(decode(raw, 1), ([[]], 1))

    def test_repair(self) -> None:
        raw = '[[1,"PER","Фир"]] [2,"LOC","Летер"] [1,"PER","Уд'
        self.assertEqual(
            decode(raw, 2, repair=True),
            ([[("PER", "Фир")], [("LOC", "Летер")]], 0),
        )
        self.assertEqual(decode(raw, 2), ([[], []], 1))

    def test_longest_non_overlapping(self) -> None:
        text = "Седа Куру Кван знал тисте эдур и Куральд Эмурланн."
        self.assertEqual(
            [(t, text[a:b]) for t, a, b in annotate(text)],
            [
                ("TITLE", "Седа"),
                ("PER", "Куру Кван"),
                ("RACE", "тисте эдур"),
                ("MAGIC", "Куральд Эмурланн"),
            ],
        )
        self.assertEqual(annotate("Седой командир, король и предатель."), [])

    def test_cascade(self) -> None:
        row = Sample("id", "test", "Вошёл капитан Трулл.", ())
        self.assertEqual(
            combine(row, [("LOC", "Трулл"), ("PER", "Фир")]),
            [("PER", "Трулл")],
        )
        self.assertEqual(
            combine(row, [("PER", "капитан Трулл")]),
            [("PER", "капитан Трулл")],
        )
        self.assertTrue(
            all(r.split == "test" for b in selected(self.rows) for r in b)
        )

    def test_bootstrap(self) -> None:
        values = [Counts(2, 1, 3), Counts(9, 4, 1)]
        self.assertEqual(bootstrap(values, values), (0, 0))

    def test_saved_calls(self) -> None:
        calls = [
            r
            for r in read_log(RESULTS / "calls.jsonl")
            if r["name"].startswith("early/")
        ]
        pred = predictions("early", self.rows, calls)
        self.assertEqual(len(pred), 48)
        self.assertEqual(
            usage(calls)["tokens"],
            sum(c["input"] + c["output_tokens"] for c in calls),
        )
        calls[0]["hash"] = "changed"
        with self.assertRaises(ValueError):
            predictions("early", self.rows, calls)

    def test_cache_and_guard(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "test.jsonl"
            env = Path(directory) / ".env"
            env.write_text("POLZA_API_KEY=example", encoding="utf-8")
            _, digest = request_data("case", NANO, "A", "B")
            path.write_text(
                json.dumps(dict(hash=digest, output="[]", rub=0.05)),
                encoding="utf8",
            )
            with patch("polza.HTTPSConnection") as conn:
                client = Client(path, 1, env)
                self.assertEqual(client.complete("case", NANO, "A", "B"), "[]")
                with self.assertRaises(RuntimeError):
                    client.complete("changed", NANO, "A", "B")
                conn.return_value.request.assert_not_called()

    def test_incomplete_batch(self) -> None:
        with self.assertRaisesRegex(IncompleteRun, "en/0"):
            predictions("en", self.rows, [])

    def test_stage_totals(self) -> None:
        calls = read_log(RESULTS / "calls.jsonl")
        *stages, total = stage_costs(calls)
        for field in ("tokens", "requests", "seconds", "rub"):
            self.assertAlmostEqual(sum(s[field] for s in stages), total[field])
        self.assertEqual(total["requests"], len(calls))

    def test_strong_models(self) -> None:
        calls = read_log(RESULTS / "calls.jsonl")
        test = [r for r in self.rows if r.split == "test"]
        dictionary = predictions("dictionary", self.rows, [])
        for tag, (model, _, _) in new_models().items():
            with self.subTest(method=tag):
                subset = [c for c in calls if c["name"].startswith(tag + "/")]
                responses = [c for c in subset if c["status"] == 200]
                self.assertEqual(len(responses), 12)
                self.assertEqual({c["model"] for c in responses}, {model})
                pred = predictions(tag, self.rows, subset)
                self.assertEqual(set(pred), {r.id for r in test})
                missed = sum(score(r, pred[r.id].entities).fn for r in test)
                errors = diagnose(test, pred, dictionary)
                self.assertEqual(
                    missed,
                    errors["wrong_type"]
                    + errors["boundary"]
                    + errors["missing"],
                )


if __name__ == "__main__":
    unittest.main()
