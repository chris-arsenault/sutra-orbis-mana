"""Model readings: generation cache and spend guard, task checks, adjudication, relational
matching, and the translate stage feeding participant threads. No network: a fake generator
answers from the request."""

import json
import re
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from . import compositions, corpus, generation, pipeline
from .discovery import readings, recipe, relations
from .embedding import Budget, SpendRefused
from .generation import GenerationError, generate_many
from .pipeline import Build
from .recording import ContractError, Recorder
from . import test_discovery
from .test_discovery import blocks as topic_blocks, topics
from .test_threads import FakeAnnotator, editions

UNIT = re.compile(r"^\[([^\]]+)\] (.*)$", re.M)
# The fake translator's dictionary: "pada N" -> the English line N.
STORY = ["Abram went to Egypt.", "There he stayed.", "And he prospered.", "The rain fell.", "Wind blew.",
         "Abram returned.", "Lot went with him.", "Lot chose the plain.", "And he settled.", "Night came."]


class FakeGenerator:
    """Answers each task from its passages, with a fixed usage, counting requests."""

    name, workers, input_price, output_price = "fake", 2, 1.0, 1.0

    def __init__(self, tag="v1", answer=None):
        self.tag, self.calls, self.answer = tag, [], answer

    def descriptor(self):
        return {"provider": "fake", "tag": self.tag}

    def estimate(self, task):
        return 0.001

    def complete(self, task):
        self.calls.append(task)
        units = UNIT.findall(task.messages[1]["content"])
        if self.answer:
            content = self.answer(task, units)
        elif task.name == "translate":
            content = {"translations": [{"unit": u, "text": STORY[int(t.split()[1])]} for u, t in units]}
        elif task.name == "adjudicate":
            content = {"decision": "uncertain", "units": [], "reason": "r"}
        else:
            raise AssertionError(task.name)
        return json.dumps(content), {"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.0001}


class GenerationTests(unittest.TestCase):
    def setUp(self):
        self.db = corpus.connect(":memory:")
        self.addCleanup(self.db.close)
        self.tasks = [readings.translate([(f"h/{i}", f"pada {i}")], "hbo", "w") for i in range(3)]

    def test_answers_are_cached_and_spend_is_recorded(self):
        g = FakeGenerator()
        budget = Budget(self.db, 1.0)
        first = generate_many(self.db, g, self.tasks, budget, "test")
        self.assertEqual(first[1], [["h/1", STORY[1]]])
        self.assertEqual(len(g.calls), 3)
        self.assertEqual(generate_many(self.db, g, self.tasks, budget, "test"), first)
        self.assertEqual(len(g.calls), 3)
        self.assertEqual(tuple(self.db.execute("SELECT count(*),round(sum(usd),6) FROM spend").fetchone()), (3, 0.0003))
        # Another generator is another cache.
        self.assertEqual(len(generation.uncached(self.db, FakeGenerator("v2"), self.tasks)), 3)

    def test_no_request_is_sent_without_a_limit_or_beyond_it(self):
        g = FakeGenerator()
        with self.assertRaises(SpendRefused):
            generate_many(self.db, g, self.tasks, Budget(self.db, None), "test")
        with self.assertRaises(SpendRefused):
            # The first batch is two requests estimated at 0.001 each.
            generate_many(self.db, g, self.tasks, Budget(self.db, 0.0015), "test")
        self.assertEqual(len(g.calls), 0)
        self.assertEqual(self.db.execute("SELECT count(*) FROM spend").fetchone()[0], 0)

    def test_a_rejected_answer_is_asked_again_with_the_reason(self):
        tries = []

        def answer(task, units):
            tries.append(task)
            ids = [u for u, _ in units]
            return {"translations": [{"unit": u, "text": "x"} for u in (ids if len(tries) > 1 else ids[::-1])]}

        task = readings.translate([("h/0", "a"), ("h/1", "b")], "hbo", "w")
        out = generate_many(self.db, FakeGenerator(answer=answer), [task], Budget(self.db, 1.0), "test")
        self.assertEqual(out[0], [["h/0", "x"], ["h/1", "x"]])
        self.assertIn("rejected", tries[1].messages[-1]["content"])
        # The answer is cached under the original request.
        self.assertEqual(generation.uncached(self.db, FakeGenerator(), [task]), [])
        with self.assertRaises(GenerationError):
            generate_many(self.db, FakeGenerator(answer=lambda t, u: {"translations": []}),
                          [readings.translate([("h/9", "c")], "hbo", "w")], Budget(self.db, 1.0), "test")


class TaskTests(unittest.TestCase):
    def test_accounts_keep_only_citations_of_the_passages_shown(self):
        task = readings.account([("e/1", "a"), ("e/2", "b")])
        out = task.validate({
            "participants": [{"name": "A", "role": "speaker", "units": ["e/1", "x/9"]},
                             {"name": "B", "role": "hearer", "units": ["x/9"]}],
            "events": [{"agent": "A", "action": "speaks to", "patient": "B", "units": ["e/2", "e/2"]}],
            "claims": [], "outcomes": []})
        self.assertEqual([p["units"] for p in out["participants"]], [["e/1"]])
        self.assertEqual(out["events"][0]["units"], ["e/2"])
        self.assertEqual(out["dropped"], 1)

    def test_contrast_points_cite_both_sides_and_disagreeing_orders_abstain(self):
        left, right = [("l/1", "a")], [("r/1", "b")]
        forward, backward = readings.contrast_tasks(left, right)
        f = forward.validate({"relation": "contradictory", "points": [
            {"kind": "contradictory", "statement": "s", "left": ["l/1"], "right": ["r/1"]},
            {"kind": "shared", "statement": "t", "left": ["l/1"], "right": []}]})
        b = backward.validate({"relation": "different", "points": [
            {"kind": "different", "statement": "u", "left": ["r/1"], "right": ["l/1"]}]})
        combined = readings.combine(f, b)
        self.assertEqual((combined["relation"], combined["agree"], combined["dropped"]), ("uncertain", False, 1))
        self.assertEqual(combined["points_swapped"][0]["left"], ["l/1"])
        self.assertEqual(readings.combine(f, {**b, "relation": "contradictory"})["relation"], "contradictory")
        with self.assertRaises(ValueError):
            forward.validate({"relation": "similar", "points": []})

    def test_adjudication_adds_and_removes_cuts_within_the_size_floor(self):
        decisions = [{"decision": "split", "units": [], "reason": ""}, {"decision": "join", "units": [], "reason": ""},
                     {"decision": "split", "units": [], "reason": ""}]
        cuts, evidence = readings.adjudicate([4], [2, 4, 5], decisions, 10, 2)
        # Split at 2 applies; join at 4 removes the cut; split at 5 would leave a one-unit segment
        # after 4 only if 4 stayed, so with 4 gone it applies.
        self.assertEqual(cuts, [2, 5])
        self.assertEqual([evidence[k]["applied"] for k in (2, 4, 5)], [True, True, True])
        cuts, evidence = readings.adjudicate([4], [5], decisions[:1], 10, 2)
        self.assertEqual((cuts, evidence[5]["applied"]), ([4], False))

    def test_ambiguous_gaps_are_peaks_near_the_prominence_threshold(self):
        score = np.array([0.0, 1.2, 0.0, 3.0, 0.0, 0.9, 0.0, np.nan, 0.2])
        found = readings.ambiguous(score, 1.0, 0.5, 10)
        self.assertEqual(found, {1: 1.2, 5: 0.9})
        self.assertEqual(list(readings.ambiguous(score, 1.0, 0.5, 1)), [5])


class AdjudicatedSegmentationTests(unittest.TestCase):
    def test_a_reading_can_remove_a_cut_and_its_evidence_is_kept(self):
        rng = np.random.default_rng(3)
        seq = topic_blocks(rng, topics(rng, 3), [(0, 8), (1, 8), (2, 8)])
        plain = recipe.intrinsic(seq)
        self.assertEqual(plain.cuts, [7, 15])
        asked = []

        def adjudicator(tasks):
            asked.extend(tasks)
            return [{"decision": "join", "units": [], "reason": "r"} for _ in tasks]

        wide = {**recipe.ADJUDICATE, "band": 100.0}
        result = recipe.intrinsic(seq, adjudicator=adjudicator, adjudicate=wide)
        self.assertTrue(asked)
        self.assertEqual(result.cuts, [])
        self.assertTrue(all(r["applied"] for k, r in result.readings.items() if r["was_cut"]))
        self.assertEqual(len(result.segments), 1)


class RelationTests(unittest.TestCase):
    def account(self, names, actions):
        a, b = names
        return {"participants": [{"name": a, "role": "r", "units": ["u"]}, {"name": b, "role": "r", "units": ["u"]}],
                "events": [{"agent": a if i % 2 == 0 else b, "action": act, "patient": b if i % 2 == 0 else a,
                            "units": ["u"]} for i, act in enumerate(actions)],
                "claims": [], "outcomes": []}

    def test_role_tokens_let_differently_named_sequences_meet(self):
        left = self.account(("Abram", "Pharaoh"), ["deceives", "rewards", "rebukes"])
        right = self.account(("Isaac", "Abimelech"), ["deceives", "rewards", "rebukes"])
        self.assertEqual(relations.render(left, True), relations.render(right, True))
        self.assertNotEqual(relations.render(left), relations.render(right))
        self.assertEqual(relations.events(left, True)[0], "P1 deceives P2")

    def test_event_sequences_align_in_order_with_consistent_roles(self):
        rng = np.random.default_rng(0)
        centres = topics(rng, 4)
        left = self.account(("A", "B"), ["x", "y", "z"])
        right = self.account(("C", "D"), ["w", "x", "y", "z"])
        found = relations.match(left, right, centres[[1, 2, 3]], centres[[0, 1, 2, 3]], recipe.RELATIONS)
        self.assertEqual([p[:2] for p in found["pairs"]], [[0, 1], [1, 2], [2, 3]])
        self.assertEqual(found["coverage"], [1.0, 0.75])
        self.assertEqual(found["role_consistency"], 1.0)
        self.assertIsNone(relations.match(self.account(("A", "B"), ["x"]), right, centres[[1]], centres,
                                          recipe.RELATIONS))

    def test_relational_discovery_pairs_only_other_editions(self):
        rng = np.random.default_rng(0)
        centres = topics(rng, 3)
        accounts = [(f"k{i}", e, self.account(("A", "B"), ["x", "y"])) for i, e in enumerate("aab")]
        renders = [centres[0], centres[0], centres[0]]
        events = [centres[[1, 2]]] * 3
        found = recipe.relational(accounts, renders, events)
        self.assertEqual(sorted((f["left"], f["right"]) for f in found), [("k0", "k2"), ("k1", "k2")])


def fake_vectors(db, space, texts, budget, language, purpose):
    """A fixed unit vector per distinct text."""
    out = []
    for text in texts:
        v = np.random.default_rng(int.from_bytes(text.encode()[:8].ljust(8, b"\0"), "little") ^ len(text)).normal(size=8)
        out.append(v / np.linalg.norm(v))
    return out


def reader(task, units):
    """Accounts with one 'moves' event per passage; contrasts that share on the first passages."""
    if task.name == "account":
        return {"participants": [{"name": "A", "role": "r", "units": [units[0][0]]}],
                "events": [{"agent": "A", "action": "moves", "patient": "B", "units": [u]} for u, _ in units],
                "claims": [], "outcomes": []}
    content = task.messages[1]["content"]
    left, right = (UNIT.findall(part) for part in content.split("\n\nRIGHT\n"))
    return {"relation": "shared", "points": [{"kind": "shared", "statement": "s", "left": [left[0][0]],
                                              "right": [right[0][0]]}]}


class ReadingStageTests(unittest.TestCase):
    """accounts, contrast and relations read the compose and parallels outputs, are served, and
    rerun only on change."""

    setUp = test_discovery.StageTests.setUp

    def build(self, stages=("compose", "parallels", "accounts", "contrast", "relations")):
        generator = FakeGenerator(answer=reader)
        settings = {**recipe.ACCOUNTS, "generator": "fake"}
        with patch.dict(generation.GENERATORS, {"fake": generator}), patch.object(recipe, "ACCOUNTS", settings), \
                patch.object(recipe, "CONTRAST", {**recipe.CONTRAST, "generator": "fake"}), \
                patch.object(pipeline, "text_vectors", fake_vectors), \
                patch.object(Build, "sequence", lambda self_, e: self.seqs[e]):
            build = Build(self.db, ["a", "b"], stages, log=lambda *_: None, spend_limit=1.0)
            for e in ("a", "b"):
                build.compose(e, self.embedded)
                build.accounts(e, self.embedded)
            build.parallels(self.embedded)
            build.contrast()
            build.relations()
        return build, generator

    def test_readings_are_recorded_served_and_reused(self):
        build, generator = self.build()
        self.assertEqual([p[0] for p in build.plan],
                         ["compose", "accounts", "compose", "accounts", "parallels", "contrast", "relations"])
        edge = self.db.execute("SELECT src,dst FROM edges WHERE kind=?", (pipeline.PARALLEL,)).fetchone()
        left = compositions.describe(self.db, edge["src"])
        detail = compositions.alignment(self.db, left["parallels"][0]["run"], left["parallels"][0]["alignment"])
        self.assertEqual(detail["contrast"]["relation"], "shared")
        self.assertEqual(detail["contrast"]["relations"], ["shared", "shared"])
        segment = self.db.execute("""SELECT key FROM compositions WHERE run=(SELECT run FROM materializations
            WHERE stage='compose' AND scope='a') AND origins LIKE '%segment:%' ORDER BY first""").fetchone()[0]
        described = compositions.describe(self.db, segment)
        self.assertEqual(described["account"]["events"][0]["action"], "moves")
        self.assertTrue(described["relations"])
        self.assertTrue(all(r["other"].startswith("composition/b/") for r in described["relations"]))
        related = self.db.execute("SELECT count(*) FROM edges WHERE kind=?", (pipeline.RELATIONAL,)).fetchone()[0]
        self.assertEqual(related, self.db.execute("SELECT count(*) FROM readings WHERE task='relation'").fetchone()[0])
        asked = len(generator.calls)
        again, generator = self.build()
        self.assertEqual((again.plan, len(generator.calls)), ([], 0))
        self.assertGreater(asked, 0)

    def test_the_paid_stages_refuse_without_a_limit(self):
        with patch.dict(generation.GENERATORS, {"fake": FakeGenerator(answer=reader)}), \
                patch.object(recipe, "ACCOUNTS", {**recipe.ACCOUNTS, "generator": "fake"}), \
                patch.object(Build, "sequence", lambda self_, e: self.seqs[e]):
            build = Build(self.db, ["a"], ("compose", "accounts"), log=lambda *_: None)
            build.compose("a", self.embedded)
            with self.assertRaises(SpendRefused):
                build.accounts("a", self.embedded)
        self.assertNotIn(("accounts", "a"), build.materialized)


class TranslateStageTests(unittest.TestCase):
    """An embedded edition without an aligned English edition is translated, and its participants
    and threads are read from the translation."""

    def setUp(self):
        self.db = corpus.connect(":memory:")
        self.addCleanup(self.db.close)
        editions(self.db, {"h": ("hbo", [("1", f"pada {i}") for i in range(10)])})
        run = self.db.execute("SELECT max(id) FROM runs").fetchone()[0]
        self.db.execute("INSERT INTO materializations VALUES('extract','h',?,'f','hx')", (run,))
        self.db.commit()
        self.generator = FakeGenerator()
        fake = {"h": SimpleNamespace(language="hbo", work="w")}
        for target in (patch.dict(pipeline.EDITIONS, fake),
                       patch.dict(generation.GENERATORS, {"fake": self.generator}),
                       patch.object(recipe, "TRANSLATE", {**recipe.TRANSLATE, "generator": "fake", "block_chars": 30}),
                       patch.object(recipe, "THREADS", {**recipe.THREADS, "min_mentions": 2, "max_gap": 5})):
            target.start()
            self.addCleanup(target.stop)

    def build(self, spend_limit=1.0, dry_run=False):
        build = Build(self.db, ["h"], ("translate", "entities", "threads"), log=lambda *_: None,
                      extractor=FakeAnnotator(), spend_limit=spend_limit, dry_run=dry_run)
        embedded = {"h": "vectors"}
        self.assertTrue(build.translatable("h", embedded, {}))
        build.translate("h")
        self.assertTrue(build.readable("h", embedded, {}))
        build.entities("h")
        build.threads("h")
        return build

    def test_threads_follow_participants_in_the_translation(self):
        dry = self.build(dry_run=True)
        self.assertEqual([p[:2] for p in dry.plan], [("translate", "h"), ("entities", "h"), ("threads", "h")])
        # Four seven-character passages fit a 30-character block: three blocks for ten passages.
        self.assertEqual(dry.paid["generation_requests"], 3)
        self.assertEqual(self.generator.calls, [])
        build = self.build()
        served = compositions.translations(self.db, "h")
        self.assertEqual(served["h/0"], STORY[0])
        self.assertEqual([r[0] for r in self.db.execute("SELECT DISTINCT layer FROM mentions")], ["translation"])
        threads_run = build.materialized[("threads", "h")]["run"]
        labels = [json.loads(r[0])["thread"]["labels"] for r in self.db.execute(
            "SELECT evidence FROM compositions WHERE run=?", (threads_run,))]
        self.assertIn(["Abram"], labels)
        self.assertEqual(compositions.participants(self.db, "h/1")[0]["layer"], "translation")
        calls = len(self.generator.calls)
        self.assertEqual(self.build().plan, [])
        self.assertEqual(len(self.generator.calls), calls)

    def test_an_english_counterpart_ports_instead_of_translating(self):
        build = Build(self.db, ["h"], ("translate",), log=lambda *_: None, extractor=FakeAnnotator())
        with patch.dict(pipeline.EDITIONS, {"t": SimpleNamespace(language="en")}):
            self.assertFalse(build.translatable("h", {"h": "v"}, {"h": {"t"}}))
        self.assertFalse(build.translatable("h", {}, {}))

    def test_the_recorder_holds_translations_to_the_edition(self):
        run = self.db.execute("SELECT max(id) FROM runs").fetchone()[0]
        recorder = Recorder(self.db, run)
        with self.assertRaises(ContractError):
            recorder.translations("h", [("h/0", "a"), ("h/0", "b")])
        with self.assertRaises(ContractError):
            recorder.translations("h", [("x/0", "a")])
        with self.assertRaises(ContractError):
            recorder.participants("h", [{"id": 1, "label": "A", "type": None, "evidence": {}}],
                                  [("h/0", 0, 5, 1, "Abram", None)], texts={"h/0": "Abrxm went"})


if __name__ == "__main__":
    unittest.main()
