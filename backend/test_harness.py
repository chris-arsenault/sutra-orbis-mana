import hashlib
import json
import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np

from . import corpus, embedding, generation, harness
from . import test_threads as threads_test, test_translation as translation_test
from .embedding import SpendRefused, space, space_key
from .experiments import translation
from .recording import Recorder
from .slices import Slice

TEXTS = {"a": ["one", "two", "", "four", "five"], "b": ["uno", "dos", "tres"], "c": ["x"]}


def fixture(db):
    """Three editions with units (a blank one in a), two-unit windows and built extract/spans."""
    for edition, texts in TEXTS.items():
        db.execute("INSERT INTO editions(id,work,tradition,language) VALUES(?,?,?,'en')", (edition, edition, "t"))
        for pos, text in enumerate(texts):
            db.execute("INSERT INTO units(id,edition_id,pos,ref,text) VALUES(?,?,?,?,?)",
                       (f"{edition}/{pos}", edition, pos, str(pos), text))
        for start in range(0, len(texts) - 1, 2):
            span = f"window/{edition}/{start}"
            db.execute("INSERT INTO spans(id,edition_id,kind) VALUES(?,?,'window')", (span, edition))
            for i in range(2):
                db.execute("INSERT INTO members VALUES(?,?,?)", (span, f"{edition}/{start + i}", i))
        run = db.execute("INSERT INTO runs(stage,scope,fingerprint,params,inputs,started) VALUES('x','x','x','{}','{}','now')").lastrowid
        for stage in ("extract", "spans"):
            db.execute("INSERT INTO materializations VALUES(?,?,?,?,?)", (stage, edition, run, "f", f"{stage}-{edition}"))
    db.commit()


def experiment(name, body, params=None, role="discovery", space_params=()):
    module = ModuleType(f"backend.experiments.{name}")
    module.__file__ = __file__
    module.EXPERIMENT, module.PARAMS, module.ROLE, module.SPACE_PARAMS = "TEST-01", params or {"k": 1}, role, space_params
    module.run = body
    sys.modules[module.__name__] = module
    return module


class HarnessTests(unittest.TestCase):
    def setUp(self):
        self.db = corpus.connect(":memory:")
        self.addCleanup(self.db.close)
        fixture(self.db)
        slices = {"dev": Slice("dev", "dev", ("a", "b"), ""), "final": Slice("final", "holdout", ("a", "b"), "")}
        patcher = patch.dict(harness.SLICES, slices, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.calls = []

        def embed(texts):
            self.calls.append(list(texts))
            return [np.ones(4, dtype="<f4") for _ in texts], 2 * len(texts)

        self.paid = SimpleNamespace(
            name="paid", price=1000.0, per_text=0.0, dimensions=4, batch=8, workers=1, embed=embed,
            languages=("en",), descriptor=lambda: {"provider": "test", "dimensions": 4},
            prepare=lambda text: text, too_long=lambda text: False)
        spaces = patch.dict(embedding.SPACES, {"paid": self.paid})
        spaces.start()
        self.addCleanup(spaces.stop)

    def run_(self, name, body, slice_="dev", overrides=None, **kwargs):
        experiment(name, body, **{k: v for k, v in kwargs.items() if k in ("params", "role", "space_params")})
        options = {k: v for k, v in kwargs.items() if k in ("spend_limit", "force", "holdout")}
        return harness.execute(self.db, name, slice_, overrides, log=lambda *_: None, **options)

    def recorded(self, table, run):
        return self.db.execute(f"SELECT count(*) FROM {table} WHERE run=?", (run,)).fetchone()[0]

    def test_identical_runs_are_reused_and_parameter_changes_make_a_new_run(self):
        def body(ctx):
            ctx.composition("a", ["a/0", "a/1"], "test")
            ctx.metric("k", ctx.params["k"])

        first, reused = self.run_("t_reuse", body)
        self.assertFalse(reused)
        self.assertEqual(self.run_("t_reuse", body), (first, True))
        second, reused = self.run_("t_reuse", body, overrides={"k": 2})
        self.assertNotEqual(second, first)
        self.assertFalse(reused)
        self.assertEqual(self.recorded("compositions", first), 1)
        self.assertEqual(self.recorded("compositions", second), 1)
        stats = json.loads(self.db.execute("SELECT stats FROM runs WHERE id=?", (second,)).fetchone()[0])
        self.assertEqual(stats["metrics"], {"k": 2})
        with patch.object(harness, "module_digest", return_value="changed code"):
            self.assertFalse(self.run_("t_reuse", body)[1])
        with self.assertRaisesRegex(harness.ContractError, "no parameters"):
            self.run_("t_reuse", body, overrides={"typo": 1})

    def test_a_failed_run_keeps_its_error_and_none_of_its_outputs(self):
        def body(ctx):
            ctx.composition("a", ["a/0"], "test")
            raise RuntimeError("method broke")

        with self.assertRaisesRegex(RuntimeError, "method broke"):
            self.run_("t_fail", body)
        run, output, stats = self.db.execute(
            "SELECT id,output,stats FROM runs WHERE stage='experiment'").fetchone()
        self.assertIsNone(output)
        self.assertIn("method broke", json.loads(stats)["error"])
        self.assertEqual(self.recorded("compositions", run), 0)
        self.assertEqual(self.recorded("composition_members", run), 0)
        with self.assertRaises(RuntimeError):
            self.run_("t_fail", body)
        self.assertEqual(self.db.execute("SELECT count(*) FROM runs WHERE stage='experiment'").fetchone()[0], 2)

    def test_compositions_follow_the_data_contract(self):
        failures = {
            "units of a only": lambda c: c.composition("a", ["a/0", "b/1"], "t"),
            "source order": lambda c: c.composition("a", ["a/1", "a/0"], "t"),
            "skips text at 1 places": lambda c: c.composition("a", ["a/0", "a/3"], "t"),
            "not in slice": lambda c: c.composition("c", ["c/0"], "t"),
            "strictly contains": lambda c: c.contain(c.composition("a", ["a/0"], "t"), c.composition("a", ["a/1"], "t")),
            "one edition": lambda c: c.contain(c.composition("a", ["a/0", "a/1"], "t"), c.composition("b", ["b/0"], "t")),
        }
        for n, (message, body) in enumerate(failures.items()):
            with self.subTest(message), self.assertRaisesRegex(harness.ContractError, message):
                self.run_(f"t_contract{n}", lambda ctx, body=body: body(ctx))

        def body(ctx):
            # Skipping the blank unit a/2 is not a gap; skipping a/1 is, and states its evidence.
            ctx.composition("a", ["a/1", "a/3"], "t")
            child = ctx.composition("a", ["a/0", "a/1"], "boundary")
            again = ctx.composition("a", ["a/0", "a/1"], "alignment", evidence={"run": 7})
            parent = ctx.composition("a", ["a/0", "a/1", "a/3", "a/4"], "merge", children=[child])
            ctx.composition("a", ["a/0", "a/3"], "resumption", gap_evidence=["same speaker"], children=())
            ctx.contain(parent, child)
            ctx.metric("same", child == again)

        run, _ = self.run_("t_valid", body)
        origins, evidence = self.db.execute("SELECT origins,evidence FROM compositions WHERE run=? AND id=2", (run,)).fetchone()
        self.assertEqual(json.loads(origins), ["boundary", "alignment"])
        self.assertEqual(json.loads(evidence), {"boundary": None, "alignment": {"run": 7}})
        self.assertEqual([tuple(r) for r in self.db.execute("SELECT parent,child FROM containment WHERE run=?", (run,))],
                         [(3, 2)])
        gaps = json.loads(self.db.execute("SELECT gaps FROM compositions WHERE run=? AND id=4", (run,)).fetchone()[0])
        self.assertEqual(gaps, [{"after": "a/0", "before": "a/3", "omitted": 1, "evidence": "same speaker"}])

    def test_alignments_advance_in_order_on_both_sides(self):
        bad = {
            "without crossing": [("a/0", "b/1", 1.0), ("a/1", "b/0", 1.0)],
            "or repeating": [("a/0", "b/0", 1.0), ("a/0", "b/0", 1.0)],
            "joins two editions": [("a/0", "a/1", 1.0)],
            "one edition": [("a/0", "b/0", 1.0), ("a/1", "c/0", 1.0)],
        }
        for n, (message, pairs) in enumerate(bad.items()):
            with self.subTest(message), self.assertRaisesRegex(harness.ContractError, message):
                self.run_(f"t_align{n}", lambda ctx, pairs=pairs: ctx.alignment(pairs))

        def body(ctx):
            left = ctx.composition("a", ["a/0", "a/1"], "t")
            ctx.alignment([("a/0", "b/0", 0.9), ("a/1", "b/0", 0.5), ("a/3", "b/2", 0.7)], raw=2.1, normalized=0.7,
                          left_coverage=0.75, right_coverage=0.67, left_composition=left, evidence={"gap_open": 1})
            ctx.candidate("a/0", 1, "b/0", {"cosine": 0.9, "csls": 0.4})

        run, _ = self.run_("t_align_ok", body)
        self.assertEqual(tuple(self.db.execute("SELECT raw,normalized,left_coverage FROM alignments WHERE run=?",
                                               (run,)).fetchone()), (2.1, 0.7, 0.75))
        self.assertEqual(self.recorded("alignment_pairs", run), 3)
        self.assertEqual(json.loads(self.db.execute("SELECT scores FROM candidates WHERE run=?", (run,)).fetchone()[0]),
                         {"cosine": 0.9, "csls": 0.4})

    def test_holdout_slices_need_an_explicit_flag(self):
        with self.assertRaisesRegex(harness.ContractError, "--holdout"):
            self.run_("t_holdout", lambda ctx: None, slice_="final")
        self.assertFalse(self.run_("t_holdout", lambda ctx: None, slice_="final", holdout=True)[1])

    def test_judgments_reach_evaluation_modules_only(self):
        seen = {}

        def discovery(ctx):
            seen["discovery"] = [hasattr(ctx, a) for a in ("judgments", "judge", "db")]

        def evaluation(ctx):
            seen["evaluation"] = [j["verdict"] for j in ctx.judgments()]
            ctx.judge("a/0~b/0", "parallel", "same order of events", ["a/0", "b/0"], "evaluation run")

        self.run_("t_discovery", discovery)
        self.assertEqual(seen["discovery"], [False, False, False])
        with self.assertRaisesRegex(harness.ContractError, "names its subject"):
            harness.record_judgment(self.db, "a/1~b/1", "parallel", "", ["a/1"], "agent source review")
        harness.record_judgment(self.db, "a/1~b/1", "unrelated", "different topics", ["a/1", "b/1"], "agent source review")
        first, _ = self.run_("t_eval", evaluation, role="evaluation")
        self.assertEqual(seen["evaluation"], ["unrelated"])
        # The judgment the run recorded is an input now, so the same evaluation runs again.
        second, reused = self.run_("t_eval", evaluation, role="evaluation")
        self.assertFalse(reused)
        self.assertEqual(seen["evaluation"], ["unrelated", "parallel"])
        self.assertEqual(self.recorded("judgments", first), 1)

    def test_vectors_come_through_the_cache_and_the_spend_guard(self):
        def body(ctx):
            vectors = ctx.vectors("a", ctx.params["space"])
            ctx.metric("vectors", sorted(vectors))

        params = {"space": "paid", "k": 1}
        with self.assertRaises(SpendRefused):
            self.run_("t_vectors", body, params=params, space_params=("space",))
        self.assertEqual(self.calls, [])
        run, _ = self.run_("t_vectors", body, params=params, space_params=("space",), spend_limit=1.0)
        embedded = sum(len(c) for c in self.calls)
        self.assertEqual(embedded, 6)  # four units with text and two windows
        stats = json.loads(self.db.execute("SELECT stats FROM runs WHERE id=?", (run,)).fetchone()[0])
        self.assertEqual(stats["metrics"]["vectors"], ["a/0", "a/1", "a/3", "a/4", "window/a/0", "window/a/2"])
        self.assertGreater(stats["spend"], 0)
        # A parameter-only change reuses every cached vector and needs no spend limit.
        self.run_("t_vectors", body, params=params, space_params=("space",), overrides={"k": 2})
        self.assertEqual(sum(len(c) for c in self.calls), embedded)
        with self.assertRaisesRegex(harness.ContractError, "SPACE_PARAMS"):
            self.run_("t_undeclared", body, params=params)

    def test_every_experiment_module_runs_on_a_fixture_slice(self):
        db = corpus.connect(":memory:")
        self.addCleanup(db.close)
        rng = np.random.default_rng(0)
        words = [f"w{i}" for i in range(300)]
        base = [" ".join(rng.choice(words, 6)) + f" Name{i // 8}" for i in range(48)]
        texts = {"x": base, "y": [" ".join(rng.choice(words, 6)) for _ in range(10)] + base[12:30]
                 + [" ".join(rng.choice(words, 6)) for _ in range(12)], "z": [" ".join(rng.choice(words, 6)) for _ in range(40)],
                 "xo": [" ".join(rng.choice(words, 4)) for _ in range(48)]}
        for edition, rows in texts.items():
            db.execute("INSERT INTO editions(id,work,tradition,language) VALUES(?,?,?,?)",
                       (edition, edition, edition, "pli" if edition == "xo" else "en"))
            for pos, text in enumerate(rows):
                db.execute("INSERT INTO units(id,edition_id,pos,ref,text,section) VALUES(?,?,?,?,?,?)",
                           (f"{edition}/{pos}", edition, pos, str(pos), text, f"s{pos // 16}"))
            for start in range(0, len(rows) - 3, 4):
                span = f"window/{edition}/{start}"
                db.execute("INSERT INTO spans(id,edition_id,kind) VALUES(?,?,'window')", (span, edition))
                db.executemany("INSERT INTO members VALUES(?,?,?)", [(span, f"{edition}/{start + i}", i) for i in range(4)])
            run = db.execute("INSERT INTO runs(stage,scope,fingerprint,params,inputs,started) VALUES('x','x','x','{}','{}','t')").lastrowid
            for stage in ("extract", "spans"):
                db.execute("INSERT INTO materializations VALUES(?,?,?,?,?)", (stage, edition, run, "f", f"{stage}-{edition}"))
        # x is the translation of xo, reference by reference, and its names are extracted participants.
        db.executemany("INSERT INTO edges VALUES(?,?,'aligned edition','',NULL,'m','align','g',?)",
                       [(f"x/{i}", f"xo/{i}", run) for i in range(48)])
        recorder = Recorder(db, run)
        recorder.participants("x", [{"id": k, "label": f"Name{k}"} for k in range(6)],
                              [(f"x/{i}", len(base[i]) - len(f"Name{i // 8}"), len(base[i]), i // 8, f"Name{i // 8}", "PERSON")
                               for i in range(48)])
        # One event per passage: its first word as the predicate, with the passage's name as subject.
        verb = [b.split()[0] for b in base]
        recorder.events("x", [{"id": i + 1, "unit": f"x/{i}", "start": 0, "stop": len(verb[i]), "lemma": verb[i],
                               "text": verb[i], "links": [],
                               "features": {"polarity": "positive", "tense": "Past", "mood": None, "modal": [],
                                            "lead": None},
                               "args": [{"role": "subj", "lemma": f"Name{i // 8}", "text": f"Name{i // 8}",
                                         "chain": i // 8, "inherited": False, "unit": f"x/{i}",
                                         "start": len(base[i]) - len(f"Name{i // 8}"), "stop": len(base[i])}]}
                              for i in range(48)])
        db.execute("INSERT INTO materializations VALUES('entities','x',?,'f','entities-x')", (run,))
        db.commit()

        def embed(batch):
            out = []
            for text in batch:
                v = np.random.default_rng(int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)).normal(size=16)
                out.append((v / np.linalg.norm(v)).astype("<f4"))
            return out, None

        free = SimpleNamespace(name="free", price=0.0, per_text=0.0, dimensions=16, batch=64, workers=1, embed=embed,
                               languages=("en", "pli"), descriptor=lambda: {"provider": "fake", "dimensions": 16},
                               prepare=lambda text: text, too_long=lambda text: False)
        modules = ["smoke", "segment", "segment_distributional", "segment_continuity", "compose", "resume", "align",
                   "order", "views", "calibrate", "rank", "threads"]
        with patch.dict(embedding.SPACES, {"free": free}), \
                patch.dict(harness.SLICES, {"fx": Slice("fx", "dev", ("x", "y", "z", "xo"), "")}):
            runs = {}
            for name in modules:
                overrides = {"space": "free"}
                if name in ("align", "order", "calibrate"):
                    overrides.update(shuffles=5, unrelated=5)
                if name == "align":
                    overrides["exhaustive_k"] = 10
                with self.subTest(name):
                    runs[name], _ = harness.execute(db, name, "fx", overrides, log=lambda *_: None)
            stats = json.loads(db.execute("SELECT stats FROM runs WHERE id=?", (runs["threads"],)).fetchone()[0])
            self.assertEqual(stats["metrics"]["x"]["threads"], 6)
            self.assertEqual(stats["metrics"]["x>xo"]["ported"], 6)
            self.assertEqual(stats["metrics"]["x>xo"]["agreement"]["spans"], 6)
            self.assertEqual(stats["counts"]["compositions"], 12)
            aligned = db.execute("SELECT left_edition,right_edition FROM alignments WHERE run=?", (runs["align"],)).fetchall()
            self.assertIn(("x", "y"), [tuple(r) for r in aligned])
            stats = json.loads(db.execute("SELECT stats FROM runs WHERE id=?", (runs["align"],)).fetchone()[0])
            self.assertTrue(0 <= stats["metrics"]["x~y"]["pruning_recall"] <= 1)
            subject = db.execute("""SELECT l.key||'~'||r.key FROM alignments a
                JOIN compositions l ON l.run=a.run AND l.id=a.left_composition
                JOIN compositions r ON r.run=a.run AND r.id=a.right_composition WHERE a.run=? LIMIT 1""",
                                 (runs["align"],)).fetchone()[0]
            harness.record_judgment(db, subject, "parallel", "the same passage", ["x/12", "y/10"], "agent source review")
            run, _ = harness.execute(db, "evaluate", "fx", {"run": runs["align"]}, log=lambda *_: None)
            stats = json.loads(db.execute("SELECT stats FROM runs WHERE id=?", (run,)).fetchone()[0])
            self.assertEqual(stats["metrics"]["judged"], 1)
            self.assertEqual(stats["metrics"]["precision_judged@5"], 1.0)
            self.reading_modules(db, runs)

    def reading_modules(self, db, runs):
        """The event modules over the recorded events, and the translation module with a fake
        generator and extractor."""
        for name in ("abstraction", "relations", "contrast", "narrative"):
            with self.subTest(name):
                runs[name], _ = harness.execute(db, name, "fx", {} if name == "narrative" else {"space": "free"},
                                                log=lambda *_: None)
        letters = "ABCDEF"

        def answer(task, units):
            return {"translations": [{"unit": u, "text": f"Name{letters[int(u.split('/')[1]) // 8]} went there."}
                                     for u, _ in units]}

        fake = translation_test.FakeGenerator(answer=answer)
        names = {f"Name{c}": "PERSON" for c in letters}
        with patch.dict(generation.GENERATORS, {"fake": fake}), patch.dict(threads_test.NAMES, names), \
                patch.object(translation, "Stanza", threads_test.FakeAnnotator):
            runs["translation"], _ = harness.execute(db, "translation", "fx", {"generator": "fake"}, spend_limit=1.0,
                                                     log=lambda *_: None)
        metrics = {n: json.loads(db.execute("SELECT stats FROM runs WHERE id=?", (runs[n],)).fetchone()[0])["metrics"]
                   for n in ("abstraction", "relations", "contrast", "narrative", "translation")}
        self.assertEqual(metrics["abstraction"]["x"]["with_events"], metrics["abstraction"]["x"]["segments"])
        self.assertGreater(metrics["relations"]["subjects"], 1)
        self.assertGreater(metrics["contrast"]["x~xo"]["counterpart"]["pairs"], 0)
        self.assertGreater(metrics["narrative"]["cloze"]["slots"], 0)
        self.assertGreater(metrics["narrative"]["documents"]["pairs"], 0)
        self.assertEqual(metrics["translation"]["xo>x"]["machine_threads"], 6)
        self.assertEqual(metrics["translation"]["xo>x"]["jaccard_median"], 1.0)
        # Identical requests are paid once: rerunning the translation module with --force asks nothing new.
        asked = len(fake.calls)
        self.assertGreater(asked, 0)
        with patch.dict(generation.GENERATORS, {"fake": fake}), patch.dict(threads_test.NAMES, names), \
                patch.object(translation, "Stanza", threads_test.FakeAnnotator):
            harness.execute(db, "translation", "fx", {"generator": "fake"}, spend_limit=1.0, force=True,
                            log=lambda *_: None)
        self.assertEqual(len(fake.calls), asked)

    def test_qwen_input_modes_are_separate_spaces(self):
        base = space("qwen3-8b-1024")
        self.assertIs(space({"base": "qwen3-8b-1024"}), base)
        instructed = space({"base": "qwen3-8b-1024", "instruction": "Retrieve parallel passages"})
        shorter = space({"base": "qwen3-8b-1024", "dimensions": 512})
        self.assertEqual(len({space_key(base), space_key(instructed), space_key(shorter)}), 3)
        self.assertEqual(instructed.prepare("text"), "Instruct: Retrieve parallel passages\nQuery:text")
        self.assertEqual(base.prepare("text"), "text")
        self.assertNotEqual(instructed.name, base.name)
        with self.assertRaises(ValueError):
            space({"base": "nomic-v1.5", "instruction": "x"})


if __name__ == "__main__":
    unittest.main()
