import json
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from . import corpus, graph
from .comparisons import saved_compare
from .embedding import Budget, LocalTEI, SpendRefused, embed_missing, slices
from .sources import ebl
from .pipeline import Build, lineage
from .research import batch_scores, metrics, ordered_pairs, sequence_score
from .source import Windows
from .sources import EDITIONS
from .spans import edition_spans, parts

GENESIS = {
    "books": [
        {
            "name": "Genesis",
            "chapters": [
                {
                    "chapter": 1,
                    "verses": [
                        {"verse": 1, "text": "  Original\nline "},
                        {"verse": 2, "text": "Second"},
                    ],
                },
                {"chapter": 6, "verses": [{"verse": 1, "text": "After a gap"}]},
            ],
        }
    ]
}


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.db = corpus.connect(":memory:")
        self.addCleanup(self.db.close)
        self.raw = json.dumps(GENESIS).encode()

    def build(self, body, edition=None, stages=("extract", "spans")):
        with (
            patch("backend.pipeline.download", return_value=body),
            patch.dict("backend.sources.scrollmapper_bible.COLLECTIONS", JPS=["Genesis"]),
            patch.dict(EDITIONS, {"gen-jps": edition or EDITIONS["gen-jps"]}),
        ):
            return Build(self.db, {"gen-jps"}, stages, log=lambda _: None).execute()

    def test_repeat_preserves_text_and_order_and_records_lineage(self):
        first = self.build(self.raw)
        self.assertEqual([p[0] for p in first.plan], ["extract", "spans"])
        self.assertEqual(self.build(self.raw).plan, [])
        result = parts(self.db, "gen-jps/1:1", "gen-jps/1:2")
        self.assertEqual([r["text"] for r in result], ["  Original\nline ", "Second"])
        self.assertEqual([r["pos"] for r in result], [0, 1])
        with self.assertRaisesRegex(ValueError, "skips sections"):
            parts(self.db, "gen-jps/1:2", "gen-jps/6:1")
        report = lineage(self.db, "gen-jps/1:1")
        self.assertEqual(report["runs"][0]["stage"], "extract")
        self.assertEqual(report["runs"][0]["stats"]["units"], 3)
        self.assertFalse(self.db.execute("SELECT 1 FROM units WHERE run IS NULL").fetchone())

    def test_changed_artifact_reruns_downstream_only_when_units_change(self):
        self.build(self.raw)
        changed = json.loads(self.raw)
        changed["books"][0]["chapters"][0]["verses"][1]["text"] = "Second, corrected"
        plan = self.build(json.dumps(changed).encode(), replace(EDITIONS["gen-jps"], edition="JPS, renamed")).plan
        self.assertEqual([p[0] for p in plan], ["extract", "spans"])
        plan = self.build(json.dumps(changed).encode(), replace(EDITIONS["gen-jps"], edition="JPS, again")).plan
        self.assertEqual([p[0] for p in plan], ["extract"], "unchanged units leave spans current")

    def test_invalid_replacement_preserves_last_edition_and_records_failure(self):
        self.build(self.raw)
        failed = self.build(self.raw, replace(EDITIONS["gen-jps"], sha256="mismatch")).failed
        self.assertEqual(list(failed), ["gen-jps"])
        self.assertEqual(parts(self.db, "gen-jps/1:2")[0]["text"], "Second")
        self.assertIn("checksum", self.db.execute("SELECT error FROM attempts").fetchone()[0])
        self.build(self.raw, replace(EDITIONS["gen-jps"], edition="retry"))
        self.assertFalse(self.db.execute("SELECT * FROM attempts").fetchall())

    def test_windows_stay_inside_consecutive_sections(self):
        self.db.execute("INSERT INTO editions(id) VALUES('e')")
        sections = ["a", "a", "a", "b", "b", "a", "a", "a"]
        self.db.executemany(
            "INSERT INTO units(id,edition_id,pos,section,ref,text) VALUES(?,?,?,?,?,?)",
            [(f"e/{n}", "e", n, s, str(n), "x") for n, s in enumerate(sections)],
        )
        spans, members = edition_spans(self.db, "e", Windows(size=3, stride=2))
        windows = {}
        for span, unit, _ in members:
            windows.setdefault(span, []).append(int(unit.split("/")[1]))
        self.assertEqual(sorted(windows.values()), [[0, 1, 2], [3, 4], [5, 6, 7]])
        self.assertEqual({s[3] for s in spans}, {"window"})

    def test_incremental_neighbors_match_full_rebuild(self):
        rng = np.random.default_rng(7)
        editions = [("a", "W1", "T1"), ("b", "W2", "T1"), ("c", "W3", "T2"), ("d", "W4", "T3"), ("f", "W1", "T2")]
        for e, work, tradition in editions:
            self.db.execute(
                "INSERT INTO editions(id,work,tradition,language) VALUES(?,?,?,'en')", (e, work, tradition)
            )
            self.db.executemany(
                "INSERT INTO units(id,edition_id,pos,section,ref,text) VALUES(?,?,?,?,?,?)",
                [(f"{e}/{n}", e, n, "s", str(n), "x") for n in range(40)],
            )

        def vectors(keys):
            v = rng.standard_normal((len(keys), 16)).astype("<f4")
            return dict(zip(keys, v / np.linalg.norm(v, axis=1, keepdims=True)))

        units = [r[0] for r in self.db.execute("SELECT id FROM units")]
        index = SimpleNamespace(vectors=vectors(units), space="test", editions={e for e, _, _ in editions})
        # Exact duplicates exercise tie-breaking.
        index.vectors["d/1"] = index.vectors["c/1"]
        index.vectors["d/2"] = index.vectors["c/1"]
        edges, _ = graph.update_neighbors(self.db, index, "unit", set(), None)
        previous = {}
        for src, dst, _, _, score, _ in sorted(edges, key=lambda e: (e[0], -e[4], e[1])):
            previous.setdefault(src, []).append((dst, score))
        index.vectors.update(vectors([u for u in units if u.startswith("c/")]))
        self.db.execute("DELETE FROM units WHERE id='b/3'")
        del index.vectors["b/3"]
        incremental, stats = graph.update_neighbors(self.db, index, "unit", {"c", "b"}, previous)
        full, _ = graph.update_neighbors(self.db, index, "unit", set(), None)
        self.assertGreater(stats["merged"], 0)

        def key(rows):
            return sorted((s, d, round(x, 5)) for s, d, _, _, x, _ in rows)

        self.assertEqual(key(incremental), key(full))


class ComparisonTests(unittest.TestCase):
    def test_unchanged_pair_reuses_saved_run_and_changes_are_diffed(self):
        db = corpus.connect(":memory:")
        self.addCleanup(db.close)
        index = SimpleNamespace(space=json.dumps({"model_id": "m"}))

        def selection(units, run):
            return {
                "id": "window/e/1" if len(units) > 1 else units[0],
                "edition": {"id": "e", "run": run},
                "span": {"run": run} if len(units) > 1 else None,
                "units": [{"id": u, "text": u} for u in units],
            }

        def result(left, score, run=1):
            return {
                "left": selection(left, run),
                "right": selection(["f/1"], run),
                "scores": {"pooled": score},
                "pairs": [{"left": left[0], "right": "f/1", "score": score}],
            }

        with patch("backend.comparisons.compare", return_value=result(["e/1", "e/2"], 0.5)):
            first = saved_compare(db, index, "window/e/1", None, "f/1")
        with patch("backend.comparisons.compare", return_value=result(["e/1", "e/2"], 0.5, run=7)):
            again = saved_compare(db, index, "window/e/1", None, "f/1")
        self.assertEqual(again["run"]["run"], first["run"]["run"], "new run ids alone are not a change")
        with patch("backend.comparisons.compare", return_value=result(["e/1", "e/3"], 0.6, run=8)):
            changed = saved_compare(db, index, "window/e/1", None, "f/1")
        self.assertEqual(len(changed["history"]), 2)
        c = changed["changes"]
        self.assertEqual(c["scores"], {"pooled": {"before": 0.5, "after": 0.6}})
        self.assertEqual(c["units"]["left"], {"added": ["e/3"], "removed": ["e/2"]})
        self.assertEqual(c["after"]["lineage"]["left lineage"]["span run"], 8)

    def test_ebl_line_ranges_use_printed_numbers(self):
        line = {"number": 132, "hasPrime": False, "prefixModifier": None, "suffixModifier": None}
        self.assertEqual(ebl.label(line), "132")
        self.assertEqual(ebl.label({**line, "number": 12, "hasPrime": True, "suffixModifier": "a"}), "12'a")


class NeighborStageTests(unittest.TestCase):
    def test_parameter_change_rebuilds_instead_of_patching(self):
        db = corpus.connect(":memory:")
        self.addCleanup(db.close)
        space = json.dumps({"model_id": "test"})
        rng = np.random.default_rng(3)
        with db:
            run = db.execute(
                "INSERT INTO runs(stage,scope,fingerprint,params,inputs,started) VALUES('embed','x','f','{}','{}','t')"
            ).lastrowid
            for e in ("dao", "analects-legge"):
                db.execute("INSERT INTO editions(id,work,tradition,language) VALUES(?,?,?,'en')",
                           (e, EDITIONS[e].work, EDITIONS[e].tradition))
                for n in range(8):
                    v = rng.standard_normal(16).astype("<f4")
                    key = f"{e}{n}"
                    db.execute("INSERT INTO vectors VALUES(?,?,?)", (space, key, (v / np.linalg.norm(v)).tobytes()))
                    db.execute("INSERT INTO units(id,edition_id,pos,section,ref,text) VALUES(?,?,?,'s',?,'x')",
                               (f"{e}/{n}", e, n, str(n)))
                    db.execute("INSERT INTO inputs VALUES(?,?,0,0,1,?,?,?)", (space, f"{e}/{n}", key, e, run))
                db.execute("INSERT INTO materializations VALUES('embed',?,?,'f',?)", (e, run, e))

        def build():
            with patch.object(Build, "key", return_value=space):
                Build(db, set(), ("index", "neighbors"), log=lambda _: None).execute()
            return db.execute("SELECT max(c) FROM (SELECT count(*) c FROM edges WHERE kind='semantic neighbor' GROUP BY src)").fetchone()[0]

        self.assertEqual(build(), 3)
        with patch("backend.graph.NEIGHBORS", 2):
            self.assertEqual(build(), 2, "stored neighbors from other parameters are not patched")


class SpendTests(unittest.TestCase):
    def setUp(self):
        self.db = corpus.connect(":memory:")
        self.addCleanup(self.db.close)
        self.calls = []

        def embed(texts):
            self.calls.append(texts)
            return [np.ones(4, dtype="<f4") for _ in texts], 10 * len(texts)

        # $1,000 per 1M tokens, so ten-token texts cost a cent each.
        self.space = SimpleNamespace(name="paid", price=1000.0, per_text=0.0, dimensions=4, batch=2, workers=1,
                                     embed=embed)
        self.missing = {f"h{n}": "x" * 30 for n in range(6)}

    def embed(self, limit):
        embed_missing(self.db, self.space, "paid-key", self.missing, Budget(self.db, limit), "en", "test")

    def test_paid_embedding_needs_a_limit_and_calls_nothing_without_one(self):
        with self.assertRaisesRegex(SpendRefused, "--spend-limit"):
            self.embed(None)
        self.assertEqual(self.calls, [])

    def test_a_job_over_the_limit_is_refused_before_any_call(self):
        with self.assertRaisesRegex(SpendRefused, "limit"):
            self.embed(0.01)
        self.assertEqual(self.calls, [])

    def test_spend_is_recorded_from_reported_tokens_and_counts_toward_the_daily_limit(self):
        self.embed(1.0)
        self.assertEqual(sum(len(c) for c in self.calls), 6)
        tokens, usd = self.db.execute("SELECT sum(tokens),sum(usd) FROM spend").fetchone()
        self.assertEqual(tokens, 60)
        self.assertAlmostEqual(usd, 0.06)
        self.db.execute("INSERT INTO spend VALUES(datetime('now'),'paid','en',1,1,1,15.0,'earlier')")
        with self.assertRaisesRegex(SpendRefused, "daily limit"):
            Budget(self.db, 100.0).allow(self.space, 100, 1, "more")


class RetrievalTests(unittest.TestCase):
    def test_oversized_unicode_unit_reconstructs_from_half_open_offsets(self):
        text = "A𐀀 word " * 60
        space = LocalTEI("http://unused")
        space._info = {"max_input_length": 64}
        # One token per character.
        with patch.object(space, "request", side_effect=lambda path, payload: [list(payload["inputs"])]):
            chunks = list(slices(space, text))
        self.assertGreater(len(chunks), 1)
        self.assertEqual("".join(text[a:b] for a, b in chunks), text)
        self.assertEqual([b for _, b in chunks[:-1]], [a for a, _ in chunks[1:]])

    def test_sequence_preserves_order_and_allows_different_unit_boundaries(self):
        matrix = np.array([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        self.assertEqual(sequence_score(matrix), 1.0)
        self.assertLess(sequence_score(matrix[:, ::-1]), 1.0)
        self.assertEqual(len(ordered_pairs(matrix)), 2)

    def test_batched_ranks_match_individual_comparisons(self):
        rng = np.random.default_rng(313)

        def vectors(shape):
            v = rng.standard_normal(shape).astype("float32")
            return v / np.linalg.norm(v, axis=-1, keepdims=True)

        def representation(v):
            return v, v.mean(axis=0) / np.linalg.norm(v.mean(axis=0)), None

        left = representation(vectors((7, 24)))
        for length in (1, 6, 11):
            targets = vectors((5, length, 24))
            for method in ("pooled", "multi", "sequence", "ordered"):
                expected = [metrics(left, representation(t))[0][method] for t in targets]
                np.testing.assert_allclose(batch_scores(left, targets, method), expected, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
