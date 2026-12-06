"""The Databricks experiment core on fixtures: validation, fingerprints, the contract, isolation."""

import hashlib
import sys
import types
import unittest
from unittest import mock

import numpy as np

from sutra import research_run
from sutra.recording import ContractError, MemoryUnits, RunRecorder, check_parse
from sutra.research_run import MODEL, Inputs, context, execute, fingerprint, plan
from sutra.slices import Slice
from sutra.sources import EDITIONS
from sutra.sources import windows as window_rule
from sutra.spans import window_rows

SMOKE = ("analects-legge", "bundahishn", "dao", "dead")


def units(edition, texts, section="1"):
    return [{"id": f"{edition}/{i}", "pos": i, "section": section, "ref": str(i), "text": t,
             "input_sha": hashlib.sha256(t.encode()).hexdigest()} for i, t in enumerate(texts)]


def inputs(**extra):
    words = ["light", "water", "earth", "sky", "fire", "", "wind", "stone", "tree", "river"]
    return Inputs(
        editions={e: {"id": e, "language": "en", "work": e, "tradition": e} for e in SMOKE},
        units={e: units(e, [f"{w} of {e}" if w else "" for w in words]) for e in SMOKE}, **extra)


class FakeEmbedder:
    """Deterministic unit vectors from the text's hash; records what it was asked for."""

    def __init__(self):
        self.asked, self.settings = [], []
        self.budget = types.SimpleNamespace(spent=0.0)

    def vectors(self, texts, setting_):
        self.asked.extend(texts)
        self.settings.append(setting_)
        out = []
        for t in texts:
            if not t.strip():
                raise ValueError("blank text")
            v = np.random.default_rng(int(hashlib.sha256(t.encode()).hexdigest()[:8], 16)).normal(size=8)
            out.append(v / np.linalg.norm(v))
        return out


def fake_module(name, role="discovery", run=lambda ctx: None, **attrs):
    module = types.ModuleType(f"sutra.experiments.{name}")
    module.EXPERIMENT, module.PARAMS, module.ROLE, module.run = "TEST", {"x": 1}, role, run
    for key, value in attrs.items():
        setattr(module, key, value)
    return mock.patch.dict(sys.modules, {module.__name__: module})


class ValidationTest(unittest.TestCase):
    def test_refusals_before_any_input(self):
        cases = [
            (("no_such_module", "smoke", {}), {"role": "discovery"}),
            (("smoke", "no_such_slice", {}), {"role": "discovery"}),
            (("smoke", "smoke", {"unknown": 1}), {"role": "discovery"}),
            (("smoke", "smoke", {"space": "nomic-v1.5"}), {"role": "discovery"}),
            (("smoke", "smoke", {"space": "qwen3-8b-1024"}), {"role": "discovery"}),
            (("smoke", "smoke", {"space": {"base": MODEL, "dimensions": 512}}), {"role": "discovery"}),
            (("smoke", "smoke", {"space": {"dimensions": 8192}}), {"role": "discovery"}),
            (("smoke", "smoke", {"space": {"dimensions": 16}}), {"role": "discovery"}),
            (("smoke", "smoke", {"space": {"instruction": " "}}), {"role": "discovery"}),
            (("evaluate", "smoke", {}), {"role": "discovery"}),
            (("smoke", "smoke", {}), {"role": "evaluation"}),
        ]
        for args, kwargs in cases:
            with self.subTest(args=args, kwargs=kwargs), self.assertRaises(ContractError):
                plan(*args, **kwargs)

    def test_holdout_slice_needs_holdout(self):
        held = Slice("held", "holdout", SMOKE, "test")
        with mock.patch.dict(research_run.SLICES, {"held": held}):
            with self.assertRaises(ContractError):
                plan("smoke", "held", role="discovery")
            self.assertEqual(plan("smoke", "held", role="discovery", holdout=True).slice, held)

    def test_generator_modules_are_refused(self):
        with fake_module("paid", GENERATOR_PARAMS=("generator",)), self.assertRaises(ContractError):
            plan("paid", "smoke", role="discovery")

    def test_slice_edition_without_silver_rows(self):
        found = inputs()
        del found.units["dead"]
        with self.assertRaises(ContractError):
            context(plan("smoke", "smoke", role="discovery"), found, FakeEmbedder())


class FingerprintTest(unittest.TestCase):
    def test_stable_and_covering_inputs_and_params(self):
        p = plan("smoke", "smoke", role="discovery")
        first, record = fingerprint(p, inputs())
        self.assertEqual(first, fingerprint(plan("smoke", "smoke", role="discovery"), inputs())[0])
        self.assertEqual(record["model"], MODEL)
        changed = inputs()
        changed.units["dao"][0] = {**changed.units["dao"][0], "input_sha": "other"}
        self.assertNotEqual(first, fingerprint(p, changed)[0])
        self.assertNotEqual(first, fingerprint(plan("smoke", "smoke", {"top": 2}, role="discovery"), inputs())[0])
        translated = inputs(translations={"dao": {"dao/0": "light"}})
        self.assertNotEqual(first, fingerprint(p, translated)[0])

    def test_evaluation_covers_judgments(self):
        p = plan("evaluate", "smoke", {"run": "abc"}, role="evaluation")
        base = fingerprint(p, inputs())[0]
        judged = inputs(judgments=[{"subject": "a~b", "verdict": "parallel"}])
        self.assertNotEqual(base, fingerprint(p, judged)[0])


class SmokeRunTest(unittest.TestCase):
    def test_windows_are_computed_and_outputs_recorded(self):
        p = plan("smoke", "smoke", role="discovery")
        embedder = FakeEmbedder()
        ctx = context(p, inputs(), embedder)
        rows, stats = execute(p, ctx)
        expected = sum(len(window_rows(e, [(u["id"], u["section"]) for u in inputs().units[e]],
                                       window_rule(EDITIONS[e]))[0]) for e in SMOKE)
        self.assertEqual(len(rows["compositions"]), expected)
        self.assertEqual(stats["counts"]["candidates"], expected * 3)
        self.assertTrue(all(r["key"].startswith("composition/") for r in rows["compositions"]))
        self.assertNotIn("", embedder.asked)
        self.assertEqual(set(rows), {"compositions", "composition_members", "candidates"})

    def test_settings_reach_the_embedder(self):
        spec = {"instruction": "Retrieve passages telling the same story", "dimensions": 1024}
        p = plan("smoke", "smoke", {"space": spec}, role="discovery")
        embedder = FakeEmbedder()
        execute(p, context(p, inputs(), embedder))
        self.assertEqual({(s.instruction, s.dimensions) for s in embedder.settings}, {(spec["instruction"], 1024)})
        self.assertNotEqual(fingerprint(p, inputs())[0],
                            fingerprint(plan("smoke", "smoke", role="discovery"), inputs())[0])

    def test_reads_stay_in_the_slice(self):
        ctx = context(plan("smoke", "smoke", role="discovery"), inputs(), FakeEmbedder())
        with self.assertRaises(ContractError):
            ctx.units("gen-jps")
        with self.assertRaises(ContractError):
            ctx.vectors("dao", "nomic-v1.5")


class TranslationExperimentTest(unittest.TestCase):
    def setUp(self):
        self.slice = Slice("pair", "dev", ("orig", "pub"), "test")
        self.found = Inputs(
            editions={"orig": {"language": "grc", "work": "w"}, "pub": {"language": "en", "work": "w"}},
            units={"orig": units("orig", ["λόγος", "φῶς"]), "pub": units("pub", ["word", "light"])},
            alignments=[("orig/0", "pub/0"), ("orig/1", "pub/1")])

    def test_original_without_translation_is_refused_before_the_run(self):
        with mock.patch.dict(research_run.SLICES, {"pair": self.slice}):
            p = plan("translation", "pair", role="discovery")
            with self.assertRaises(ContractError):
                context(p, self.found)
            self.found.translations = {"orig": {"orig/0": "word", "orig/1": "light"}}
            with self.assertRaises(ContractError):  # translated but not yet parsed
                context(p, self.found)
            self.found.parses = {"orig": {"layer": "translation", "parser": "p", "texts_sha": "t",
                                          "chains": [{"id": 1, "label": "Word"}],
                                          "mentions": [["orig/0", 0, 4, 1, "word", None]], "events": []}}
            ctx = context(p, self.found)
            self.assertEqual(ctx.aligned("orig", "pub"), {"orig/0": ["pub/0"], "orig/1": ["pub/1"]})
            _, stats = execute(p, ctx)
            self.assertEqual(stats["metrics"]["orig>pub"]["translated_units"], 2)


class IsolationTest(unittest.TestCase):
    def test_only_the_evaluation_context_reads_judgments(self):
        found = inputs(judgments=[{"subject": "q~t", "verdict": "parallel"}], results={"run1": [("q~t", 0.9)]})
        discovery = context(plan("smoke", "smoke", role="discovery"), found, FakeEmbedder())
        self.assertFalse(hasattr(discovery, "judgments"))
        self.assertFalse(hasattr(discovery, "results"))
        judgment = {"subject": "q~u", "verdict": "unrelated", "rationale": "different events",
                    "evidence": ["dao/1"], "source": "agent source review"}
        p = plan("evaluate", "smoke", {"run": "run1", "judgments": [judgment]}, role="evaluation")
        rows, stats = execute(p, context(p, found))
        self.assertEqual([r["subject"] for r in rows["judgments"]], ["q~u"])
        self.assertEqual(stats["metrics"]["judged"], 1)

    def test_evaluation_needs_a_loaded_discovery_run(self):
        with self.assertRaises(ContractError):
            context(plan("evaluate", "smoke", role="evaluation"), inputs())
        with self.assertRaises(ContractError):
            context(plan("evaluate", "smoke", {"run": "missing"}, role="evaluation"), inputs())

    def test_runs_cannot_record_the_other_roles_outputs(self):
        def record(ctx):
            ctx.composition("dao", ["dao/0"], origin="test")

        with fake_module("stray", role="evaluation", run=record):
            p = plan("stray", "smoke", role="evaluation")
            with self.assertRaises(ContractError):
                execute(p, research_run.EvaluationContext(p, inputs()))

    def test_judgments_need_every_field(self):
        ctx = research_run.EvaluationContext(plan("evaluate", "smoke", role="evaluation"), inputs())
        with self.assertRaises(ContractError):
            ctx.judge("q~t", "parallel", "", ["dao/1"], "agent")


class ContractTest(unittest.TestCase):
    def setUp(self):
        self.recorder = RunRecorder(MemoryUnits([{**u, "edition_id": "e"} for u in units("e", ["a", "b", "", "c"])]
                                                + [{**u, "edition_id": "f"} for u in units("f", ["x", "y"])]))

    def test_composition_gaps_need_evidence(self):
        with self.assertRaises(ContractError):
            self.recorder.composition("e", ["e/0", "e/3"], origin="o")
        cid = self.recorder.composition("e", ["e/0", "e/3"], origin="o", gap_evidence=["skips b"])
        self.assertEqual(self.recorder.composition("e", ["e/0", "e/3"], origin="p", gap_evidence=["again"]), cid)
        self.assertEqual(self.recorder.rows["compositions"][0]["origins"], '["o", "p"]')
        # A blank unit is not a gap.
        self.recorder.composition("e", ["e/1", "e/3"], origin="o")

    def test_alignments_do_not_cross(self):
        with self.assertRaises(ContractError):
            self.recorder.alignment([("e/0", "f/1", 1.0), ("e/1", "f/0", 1.0)])
        self.recorder.alignment([("e/0", "f/0", 1.0), ("e/1", "f/1", 1.0)])
        self.assertEqual(len(self.recorder.rows["alignment_pairs"]), 2)

    def test_check_parse(self):
        rows = units("g", ["Abram went", "he left"])
        chains = [{"id": 1, "label": "Abram", "type": "PERSON", "evidence": {}}]
        mentions = [("g/0", 0, 5, 1, "Abram", "PERSON"), ("g/1", 0, 2, 1, "he", None)]
        events = [{"id": 1, "unit": "g/0", "start": 6, "stop": 10, "lemma": "go", "text": "went", "features": {},
                   "args": [{"role": "nsubj", "unit": "g/0", "start": 0, "stop": 5, "text": "Abram", "chain": 1}],
                   "links": []}]
        check_parse("g", rows, chains, mentions, events)
        with self.assertRaises(ContractError):
            check_parse("g", rows, chains, [("g/0", 0, 4, 1, "Abram", None)], events)
        with self.assertRaises(ContractError):
            check_parse("g", rows, chains, mentions, [{**events[0], "args": [{**events[0]["args"][0], "chain": 9}]}])
        with self.assertRaises(ContractError):  # the translation layer reads the translation's characters
            check_parse("g", rows, chains, mentions, events, texts={"g/0": "Abraham went", "g/1": "he left"})


if __name__ == "__main__":
    unittest.main()
