"""Participant extraction, continuity, threads and porting to an aligned original."""

import json
import re
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from . import compositions, corpus, pipeline
from .discovery import hierarchy, recipe
from .discovery.entities import Participants, members_of, threads
from .discovery.port import port
from .entities import blocks, participants
from .pipeline import Build
from .recording import ContractError, Recorder
from .test_discovery import sequence, topics, unit

NAMES = {"Abram": "PERSON", "Sarai": "PERSON", "Lot": "PERSON", "Egypt": "GPE"}


class FakeAnnotator:
    """Names in NAMES are proper nouns and named entities; within a block every mention of a
    name, and each 'he' after it, is one coreference chain; numbers are quantities."""

    name = "fake"
    languages = {"en"}

    def __init__(self, tag="v1"):
        self.tag, self.calls = tag, 0

    def descriptor(self):
        return {"extractor": self.name, "tag": self.tag}

    def annotate(self, texts):
        self.calls += 1
        out = []
        for text in texts:
            entities, chains, proper, last = [], {}, [], None
            for m in re.finditer(r"[A-Za-z]+", text):
                word, span = m.group(), (m.start(), m.end())
                if word in NAMES:
                    entities.append((*span, NAMES[word]))
                    proper.append(span)
                    if word != "Egypt":
                        chains.setdefault(word, []).append(span)
                        last = word
                elif word == "he" and last:
                    chains[last].append(span)
                elif word == "three":
                    entities.append((*span, "CARDINAL"))
            out.append({"entities": entities, "chains": [c for c in chains.values() if len(c) > 1], "proper": proper})
        return out


def editions(db, rows):
    """rows: {edition: (language, [(section, text), ...])}; unit ids are '<edition>/<i>'."""
    for e, (language, units) in rows.items():
        db.execute("INSERT INTO editions(id,work,tradition,language,url) VALUES(?,?,?,?,?)",
                   (e, "w", "t", language, f"https://example.invalid/{e}"))
        db.executemany("INSERT INTO units(id,edition_id,pos,ref,text,section) VALUES(?,?,?,?,?,?)",
                       [(f"{e}/{i}", e, i, str(i), text, section) for i, (section, text) in enumerate(units)])
    db.execute("INSERT INTO runs(stage,scope,fingerprint,params,inputs,started) VALUES('test','x','f','{}','{}','t')")
    db.commit()


class ExtractionTests(unittest.TestCase):
    def test_blocks_stay_in_one_section_and_skip_blank_units(self):
        units = [{"id": i, "section": s, "text": t} for i, (s, t) in enumerate(
            [("1", "aaaa"), ("1", " "), ("1", "bbbb"), ("2", "cccc"), ("2", "d" * 30)])]
        self.assertEqual([[u for u, _, _ in b] for b in blocks(units, 12)], [[0, 2], [3], [4]])
        self.assertEqual(blocks(units, 12)[0][1][1], 6)  # after "aaaa" and the separator

    def test_chains_link_across_blocks_by_proper_name_and_mentions_are_exact(self):
        texts = [("1", "Abram went down to Egypt and he stayed."), ("1", "Then he took three sheep."),
                 ("2", "Abram spoke to Lot."), ("2", "And Lot said nothing; he left.")]
        db = corpus.connect(":memory:")
        self.addCleanup(db.close)
        editions(db, {"g": ("en", texts)})
        units = [dict(r) for r in db.execute("SELECT id,section,text FROM units ORDER BY pos")]
        chains, mentions, stats = participants(units, FakeAnnotator(), max_chars=200)
        self.assertEqual(stats["blocks"], 2)
        by_label = {c["label"]: c for c in chains}
        self.assertEqual(set(by_label), {"Abram", "Lot", "Egypt"})
        abram = by_label["Abram"]
        self.assertEqual(abram["evidence"]["block_chains"], 2)
        self.assertEqual(abram["evidence"]["linked_by"], ["abram"])
        self.assertEqual(abram["type"], "PERSON")
        self.assertEqual(by_label["Egypt"]["type"], "GPE")
        self.assertNotIn("three", [m[4] for m in mentions])
        # 'he' in the second unit belongs to Abram's chain from the first block.
        self.assertIn(("g/1", 5, 7, abram["id"], "he", None), mentions)
        recorder = Recorder(db, 1)
        recorder.participants("g", chains, mentions)
        row = db.execute("SELECT mentions,units FROM chains WHERE label='Abram'").fetchone()
        self.assertEqual(tuple(row), (4, 3))

    def test_recorder_refuses_a_mention_that_is_not_the_units_text(self):
        db = corpus.connect(":memory:")
        self.addCleanup(db.close)
        editions(db, {"g": ("en", [("1", "Abram went")])})
        with self.assertRaises(ContractError):
            Recorder(db, 1).participants("g", [{"id": 1, "label": "Abram"}], [("g/0", 0, 4, 1, "Abram", None)])
        with self.assertRaises(ContractError):
            Recorder(db, 1).participants("g", [{"id": 1, "label": "Abram"}, {"id": 2, "label": "x"}],
                                         [("g/0", 0, 5, 1, "Abram", None)])


def present(n, chains):
    """Participants over n units; chains maps a chain id to the unit indices that mention it."""
    units = [f"u/{i}" for i in range(n)]
    return Participants(units, [(units[i], c) for c, where in chains.items() for i in where],
                        {c: f"P{c}" for c in chains})


class ThreadTests(unittest.TestCase):
    params = {**recipe.THREADS, "max_share": 0.9}

    def test_persistence_rises_where_the_participants_change(self):
        p = present(20, {1: range(0, 10), 2: range(10, 20)})
        values = p.persistence(3)
        self.assertEqual(int(np.nanargmax(values)), 9)
        self.assertTrue(np.isnan(present(6, {1: [0]}).persistence(1)[3]))

    def test_short_absences_bridge_and_long_ones_become_gaps_or_split(self):
        p = present(60, {1: [0, 2, 4, 20, 21, 22], 9: range(0, 60, 1)})
        [thread] = threads(p, {**self.params, "max_gap": 20})
        self.assertEqual(thread["runs"], [[0, 5], [20, 23]])
        self.assertEqual(thread["gaps"], [{"absent": ["P1"], "units": 15}])
        members, gaps = members_of(thread, p.units)
        self.assertEqual(len(members), 8)
        self.assertEqual(gaps, {4: thread["gaps"][0]})
        self.assertEqual([t["runs"] for t in threads(p, {**self.params, "max_gap": 10})], [[[0, 5]], [[20, 23]]])

    def test_ubiquitous_participants_do_not_thread_and_identical_threads_merge(self):
        p = present(30, {1: range(5, 10), 2: range(5, 10), 3: range(30)})
        [thread] = threads(p, self.params)
        self.assertEqual(thread["chains"], [1, 2])
        self.assertEqual(thread["mentioning_units"], {"P1": 5, "P2": 5})

    def test_resumption_can_rest_on_shared_participants(self):
        rng = np.random.default_rng(1)
        centres = topics(rng, 3)
        vectors = [unit(rng, centres[t]) for t, size in [(0, 8), (1, 8), (0, 8), (2, 8), (0, 8)] for _ in range(size)]
        seq = sequence("r", vectors)
        p = Participants(seq.units, [(seq.units[i], 7) for i in (2, 5, 17, 20)] + [(seq.units[i], 8) for i in range(40)],
                         {7: "Xanthos", 8: "the narrator"})
        segments = [(0, 8), (8, 16), (16, 24), (24, 32), (32, 40)]
        found = hierarchy.resumptions(seq, segments, recipe.RESUME, p)
        self.assertEqual([(f["first"], f["second"]) for f in found], [(0, 2)])
        self.assertEqual((found[0]["continuity"], found[0]["shared"][0]), ("entities", "Xanthos"))
        result = recipe.intrinsic(seq, participants=p)
        self.assertEqual(result.continuity, {"resume": "entities"})
        self.assertEqual(recipe.intrinsic(seq).continuity, {"resume": "lexical"})


class PortTests(unittest.TestCase):
    # Original o/0..o/9; o/3 has no translation counterpart; o/6 is the counterpart of t/9.
    mapping = {"t/0": ["o/0"], "t/1": ["o/1"], "t/2": ["o/2"], "t/3": ["o/4"], "t/4": ["o/5"], "t/5": ["o/7"],
               "t/6": ["o/8"], "t/9": ["o/6"]}
    texted = [(i, f"o/{i}") for i in range(10)]

    def ported(self, members, gaps, min_coverage=0.5):
        aligned = {u for v in self.mapping.values() for u in v}
        return port(members, gaps, self.mapping, aligned, self.texted, min_coverage)

    def test_unaligned_units_fill_and_outside_counterparts_leave_a_gap(self):
        result = self.ported(["t/0", "t/1", "t/2", "t/3", "t/4", "t/5", "t/6"], {})
        self.assertEqual(result["units"], ["o/0", "o/1", "o/2", "o/3", "o/4", "o/5", "o/7", "o/8"])
        self.assertEqual(result["filled"], ["o/3"])
        self.assertEqual(len(result["gap_evidence"]), 1)
        self.assertIn("outside", result["gap_evidence"][0])
        self.assertEqual(result["coverage"], 1.0)

    def test_a_translation_gap_carries_over_and_coverage_gates(self):
        evidence = {"absent": ["Abram"], "units": 2}
        result = self.ported(["t/0", "t/1", "t/4", "t/5"], {1: evidence})
        self.assertEqual(result["units"], ["o/0", "o/1", "o/5", "o/7"])
        self.assertEqual(result["gap_evidence"][0], {"ported_gap": evidence, "omitted": 3})
        self.assertIsNone(self.ported(["t/0", "t/7", "t/8"], {}, min_coverage=0.5))

    def test_ported_composition_satisfies_the_recorder(self):
        db = corpus.connect(":memory:")
        self.addCleanup(db.close)
        editions(db, {"o": ("pli", [("1", f"text {i}") for i in range(10)])})
        result = self.ported(["t/0", "t/1", "t/2", "t/3", "t/4", "t/5", "t/6"], {})
        cid = recipe.record_port(Recorder(db, 1), "o", "composition/t/x", "t", ["thread"], result)
        gaps = json.loads(db.execute("SELECT gaps FROM compositions WHERE id=?", (cid,)).fetchone()[0])
        self.assertEqual([(g["after"], g["before"], g["omitted"]) for g in gaps], [("o/5", "o/7", 1)])


class StageTests(unittest.TestCase):
    """entities, threads and port materialize, are served, and rerun only on change."""

    def setUp(self):
        self.db = corpus.connect(":memory:")
        self.addCleanup(self.db.close)
        story = ["Abram went to Egypt.", "There he stayed.", "And he prospered.", "The rain fell.", "Wind blew.",
                 "Abram returned.", "Lot went with him.", "Lot chose the plain.", "And he settled.", "Night came."]
        editions(self.db, {"t": ("en", [("1", s) for s in story]),
                           "o": ("pli", [("1", f"pada {i}") for i in range(10)])})
        run = self.db.execute("INSERT INTO runs(stage,scope,fingerprint,params,inputs,started) VALUES('align','g','f','{}','{}','t')").lastrowid
        self.db.executemany("INSERT INTO edges VALUES(?,?,'aligned edition','',NULL,'m','align','g',?)",
                            [(f"o/{i}", f"t/{i}", run) for i in range(10)])
        self.db.execute("INSERT INTO materializations VALUES('align','g',?,'f','aligned')", (run,))
        self.db.execute("INSERT INTO materializations VALUES('extract','t',?,'f','tx')", (run,))
        self.db.execute("INSERT INTO materializations VALUES('extract','o',?,'f','ox')", (run,))
        self.db.commit()
        fake = {"t": SimpleNamespace(language="en"), "o": SimpleNamespace(language="pli")}
        for target in (patch.dict(pipeline.EDITIONS, fake), patch.object(pipeline, "alignment", lambda e: "g"),
                       patch.object(recipe, "THREADS", {**recipe.THREADS, "min_mentions": 2, "max_gap": 5})):
            target.start()
            self.addCleanup(target.stop)

    def build(self, annotator):
        build = Build(self.db, ["t", "o"], ("entities", "threads", "port"), log=lambda *_: None, extractor=annotator)
        counterparts = pipeline.graph.counterparts(self.db)
        readable = [e for e in ("t", "o") if build.readable(e, {"o": "vectors"}, counterparts)]
        self.assertEqual(readable, ["t"])
        for e in readable:
            build.entities(e)
            build.threads(e)
        build.port(readable, counterparts, {"t", "o"})
        return build

    def test_threads_are_ported_onto_the_original_and_served(self):
        build = self.build(FakeAnnotator())
        self.assertEqual([p[:2] for p in build.plan], [("entities", "t"), ("threads", "t"), ("port", "t>o")])
        threads_run = build.materialized[("threads", "t")]["run"]
        labels = [json.loads(r[0])["thread"]["labels"] for r in self.db.execute(
            "SELECT evidence FROM compositions WHERE run=?", (threads_run,))]
        self.assertIn(["Abram"], labels)
        self.assertIn(["Lot"], labels)
        port_run = build.materialized[("port", "t>o")]["run"]
        key, evidence = self.db.execute("SELECT key,evidence FROM compositions WHERE run=? AND edition_id='o' ORDER BY first",
                                        (port_run,)).fetchone()
        source = json.loads(evidence)["port"]["from"]
        self.assertEqual([u["id"] for u in compositions.units(self.db, key)],
                         [u["id"].replace("t/", "o/") for u in compositions.units(self.db, source)])
        self.assertEqual(compositions.describe(self.db, key)["stage"]["stage"], "port")
        self.assertIn(key, [c["key"] for c in compositions.containing(self.db, "o/0")])
        via = compositions.participants(self.db, "o/1")
        self.assertEqual([(p["label"], p["unit"], p["via"]) for p in via], [("Abram", "t/1", "t")])

    def test_unchanged_reruns_nothing_and_a_new_extractor_reruns_the_chain(self):
        self.build(FakeAnnotator())
        annotator = FakeAnnotator()
        self.assertEqual(self.build(annotator).plan, [])
        self.assertEqual(annotator.calls, 0)
        plan = self.build(FakeAnnotator("v2")).plan
        self.assertEqual(plan[0][:2], ("entities", "t"))
        # Identical extraction output leaves threads and ports current.
        self.assertEqual([p[:2] for p in plan], [("entities", "t")])


if __name__ == "__main__":
    unittest.main()
