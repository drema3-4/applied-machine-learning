"""Offline regression tests. No API credentials required."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from analyze import bootstrap, predictions, usage
from cascade import combine, selected
from corpus import annotate
from experiment import groups
from ner import RESULTS, Counts, Sample, load_samples, locate, score
from polza import NANO, Client, read_log, request_data
from prompts import decode, example, numbered


class BenchmarkTests(unittest.TestCase):
    def setUp(self) -> None:
        self.rows = load_samples()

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


if __name__ == "__main__":
    unittest.main()
