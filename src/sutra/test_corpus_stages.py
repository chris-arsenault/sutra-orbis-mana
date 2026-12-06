"""Pure functions of the corpus job's enrichment and neighbor tasks."""

import json
import unittest
from datetime import date

import numpy as np

from sutra.initial import HELD_OUT, INITIAL
from sutra.jobs.common import selection
from sutra.linguistics import layer, texts_sha
from sutra.neighbors import Space, update
from sutra.slices import SLICES
from sutra.translation_batches import check, instructions_version, parse_lines


class InitialSetTest(unittest.TestCase):
    def test_no_selection_is_the_initial_set(self):
        self.assertEqual(selection(""), sorted(INITIAL))
        self.assertEqual(selection(" dao, gen-jps "), ["dao", "gen-jps"])

    def test_editions_outside_the_initial_set_are_refused(self):
        with self.assertRaisesRegex(ValueError, "Not in the initial set.*mahabharata"):
            selection("dao,mahabharata")
        with self.assertRaisesRegex(ValueError, "Unknown editions: no-such"):
            selection("no-such")

    def test_slices_stay_inside_the_initial_set(self):
        for s in SLICES.values():
            self.assertLessEqual(set(s.editions), INITIAL)
            if s.role != "holdout":
                self.assertFalse(set(s.editions) & set(HELD_OUT))


def unit_vector(*values):
    v = np.asarray(values, dtype="<f4")
    return v / np.linalg.norm(v)


class NeighborsTest(unittest.TestCase):
    def setUp(self):
        self.ids = ["a/1", "a/2", "b/1", "c/1"]
        self.editions = ["a", "a", "b", "c"]
        self.works = ["wa", "wa", "wb", "wc"]
        self.traditions = ["ta", "ta", "tb", "tb"]
        self.matrix = np.stack([unit_vector(1, 0), unit_vector(0, 1), unit_vector(1, 0.1), unit_vector(0.1, 1)])

    def space(self, matrix=None):
        return Space(self.ids, self.editions, self.works, self.traditions, self.matrix if matrix is None else matrix)

    def test_excludes_same_tradition_and_work(self):
        picks, _ = update(self.space(), set(), None, k=3)
        by_id = {self.ids[q]: [t for t, _ in hits] for q, hits in picks.items()}
        self.assertEqual(by_id["a/1"], ["b/1", "c/1"])
        self.assertEqual(by_id["b/1"], ["a/1", "a/2"])  # c shares tradition tb with b

    def test_incremental_update_equals_full_build(self):
        first, _ = update(self.space(), set(), None, k=2)
        previous = {self.ids[q]: hits for q, hits in first.items()}
        moved = self.matrix.copy()
        moved[3] = unit_vector(1, 0.2)
        incremental, stats = update(self.space(moved), {"c"}, previous, k=2)
        full, _ = update(self.space(moved), set(), None, k=2)
        self.assertEqual(incremental, full)
        self.assertGreater(stats["recomputed"], 0)


UNITS = {"e/1": ("e", "sha1"), "e/2": ("e", "sha2")}
TEXTS = [{"id": "e/1", "text": "Ἐν ἀρχῇ"}, {"id": "e/2", "text": " "}, {"id": "e/3", "text": "ἦν"}]


class TranslationBatchTest(unittest.TestCase):
    units = UNITS

    def row(self, unit="e/1", sha="sha1", text="In the beginning", translator="claude 2026-12-05"):
        return {"unit_id": unit, "input_sha": sha, "text": text, "translator": translator,
                "instructions": instructions_version(), "translated_on": "2026-12-05"}

    def test_valid_batch_loads_and_reload_adds_nothing(self):
        result = check([self.row(), self.row("e/2", "sha2", "Then")], self.units, {})
        self.assertEqual((len(result.rows), result.skipped, result.errors), (2, 0, []))
        self.assertEqual(result.rows[0]["edition_id"], "e")
        self.assertEqual(result.rows[0]["translated_on"], date(2026, 12, 5))
        loaded = {(r["input_sha"], r["translator"]): r["text"] for r in result.rows}
        again = check([self.row(), self.row("e/2", "sha2", "Then")], self.units, loaded)
        self.assertEqual((again.rows, again.skipped, again.errors), ([], 2, []))

    def test_any_error_rejects_the_whole_batch(self):
        for bad in (self.row(sha="stale"), self.row(unit="e/9"), self.row(text="  "),
                    {**self.row(), "translated_on": "5 Dec"}):
            result = check([self.row("e/2", "sha2", "Then"), bad], self.units, {})
            self.assertEqual(result.rows, [])
            self.assertTrue(result.errors)

    def test_conflicting_or_repeated_translation_is_rejected(self):
        self.assertTrue(check([self.row(), self.row()], self.units, {}).errors)
        self.assertTrue(check([self.row()], self.units, {("sha1", "claude 2026-12-05"): "Other"}).errors)

    def test_lines_need_exactly_the_fields(self):
        rows, errors = parse_lines(b'{"unit_id": "e/1"}\nnot json\n\n' + json.dumps(self.row()).encode())
        self.assertEqual(len(rows), 1)
        self.assertEqual(len(errors), 2)

    def test_instructions_version_is_read_from_the_shipped_file(self):
        self.assertRegex(instructions_version(), r"^translation\.md v\d+$")


class FakeSpace:
    price, batch, workers, dimensions = 1e4, 2, 1, 2  # one cent per token keeps the arithmetic visible

    def __init__(self):
        self.calls = []

    def prepare(self, text):
        return text

    def too_long(self, text):
        return len(text) > 4

    def embed(self, texts, key=None):
        self.calls.append((list(texts), key))
        return [unit_vector(len(t), 1) for t in texts], sum(len(t) for t in texts)


class FakeStore:
    def __init__(self):
        self.rows = {}

    def known(self, model, shas):
        return {h: np.asarray(self.rows[model, h]["vector"], "<f4") for h in shas if (model, h) in self.rows}

    def put(self, rows):
        for r in rows:
            self.rows.setdefault((r["model"], r["input_sha"]), r)


class EmbedderTest(unittest.TestCase):
    def embedder(self, limit, today=0.0):
        from sutra.embedder import Budget, Embedder

        self.space, self.store = FakeSpace(), FakeStore()
        return Embedder(self.store, Budget(limit, today), "key", self.space)

    def test_pays_once_and_splits_oversized_texts(self):
        embedder = self.embedder(limit=100.0)
        first = embedder.vectors(["abc", "abcdefgh"])
        self.assertEqual(len(first), 2)
        stored = {r["parts"]: r for r in self.store.rows.values()}
        self.assertEqual(sorted(stored), [1, 2])
        self.assertEqual(sum(r["tokens"] for r in self.store.rows.values()), 11)
        calls = len(self.space.calls)
        embedder.vectors(["abcdefgh", "abc"])
        self.assertEqual(len(self.space.calls), calls)

    def test_refuses_before_any_request(self):
        from sutra.embedding import SpendRefused

        for limit, today in ((0.0, 0.0), (0.01, 0.0), (100.0, 4.99)):
            embedder = self.embedder(limit, today)
            with self.assertRaises(SpendRefused):
                embedder.vectors(["abcdefgh"])
            self.assertEqual(self.space.calls, [])
            self.assertEqual(self.store.rows, {})

    def test_blank_texts_are_refused(self):
        with self.assertRaises(ValueError):
            self.embedder(limit=1.0).vectors([" "])

    def test_instructions_are_stored_apart_and_dimensions_are_read_from_full_vectors(self):
        from sutra.embedder import DEFAULT, MODEL, Setting, setting

        embedder = self.embedder(limit=100.0)
        embedder.vectors(["ab"])
        instructed = Setting("Find", 2)
        embedder.vectors(["ab"], instructed)
        self.assertEqual(self.space.calls[-1][0], ["Instruct: Find\nQuery:ab"])
        self.assertEqual({m for m, _ in self.store.rows}, {DEFAULT.stored, instructed.stored})
        calls = len(self.space.calls)
        [short] = embedder.vectors(["ab"], Setting(None, 1))
        self.assertEqual(len(self.space.calls), calls)
        self.assertEqual(short.shape, (1,))
        self.assertAlmostEqual(float(np.linalg.norm(short)), 1.0, places=6)
        self.assertEqual(setting(MODEL), DEFAULT)
        self.assertEqual(setting({"instruction": "Find", "dimensions": 64}), Setting("Find", 64))
        for bad in ("qwen3-8b-1024", {"dimensions": 0}, {"instruction": ""}, {"base": MODEL}):
            with self.assertRaises(ValueError):
                setting(bad)


class LinguisticsLayerTest(unittest.TestCase):
    units = TEXTS

    def test_english_is_read_natively(self):
        self.assertEqual(layer("en", self.units, {}, {"en"}), ("native", self.units))

    def test_other_languages_need_a_complete_translation(self):
        partial = {"e/1": [(date(2026, 12, 5), "t", "In the beginning")]}
        self.assertIsNone(layer("grc", self.units, partial, {"en"}))
        complete = {**partial, "e/3": [(date(2026, 12, 4), "b", "old"), (date(2026, 12, 5), "a", "was")]}
        name, read = layer("grc", self.units, complete, {"en"})
        self.assertEqual(name, "translation")
        self.assertEqual([u["text"] for u in read], ["In the beginning", "", "was"])

    def test_texts_sha_changes_with_any_text(self):
        changed = [*self.units[:2], {"id": "e/3", "text": "ἦν."}]
        self.assertNotEqual(texts_sha(self.units), texts_sha(changed))


if __name__ == "__main__":
    unittest.main()
