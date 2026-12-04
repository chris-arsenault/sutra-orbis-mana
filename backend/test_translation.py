"""Machine translation: generation cache and spend guard, the translation task's check, and the
translate stage feeding participant threads. No network: a fake generator answers from the
request."""

import json
import re
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from . import compositions, corpus, generation, pipeline
from .discovery import recipe
from .embedding import Budget, SpendRefused
from .generation import GenerationError, generate_many
from .pipeline import Build
from .recording import ContractError, Recorder
from .test_threads import FakeAnnotator, editions
from .translation import translate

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
        else:
            raise AssertionError(task.name)
        return json.dumps(content), {"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.0001}


class GenerationTests(unittest.TestCase):
    def setUp(self):
        self.db = corpus.connect(":memory:")
        self.addCleanup(self.db.close)
        self.tasks = [translate([(f"h/{i}", f"pada {i}")], "hbo", "w") for i in range(3)]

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

        task = translate([("h/0", "a"), ("h/1", "b")], "hbo", "w")
        out = generate_many(self.db, FakeGenerator(answer=answer), [task], Budget(self.db, 1.0), "test")
        self.assertEqual(out[0], [["h/0", "x"], ["h/1", "x"]])
        self.assertIn("rejected", tries[1].messages[-1]["content"])
        # The answer is cached under the original request.
        self.assertEqual(generation.uncached(self.db, FakeGenerator(), [task]), [])
        with self.assertRaises(GenerationError):
            generate_many(self.db, FakeGenerator(answer=lambda t, u: {"translations": []}),
                          [translate([("h/9", "c")], "hbo", "w")], Budget(self.db, 1.0), "test")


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

    def test_without_a_limit_the_translate_stage_refuses(self):
        with self.assertRaises(SpendRefused):
            self.build(spend_limit=None)
        self.assertEqual(self.generator.calls, [])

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
