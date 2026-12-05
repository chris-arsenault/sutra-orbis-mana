"""Events from dependency parses, narrative chains, structure-mapping alignment, structural
contrast, discourse marks, and the entities, schemas, relations and contrast stages. Parses here
are written by hand in Universal Dependencies form; no parser model runs."""

import json
import re
import unittest
from unittest.mock import patch

import numpy as np

from . import compositions, corpus, pipeline
from .discovery import analogy, calibration, events, narrative, recipe
from .entities import read
from .pipeline import Build
from .recording import ContractError, Recorder
from .test_discovery import sequence, topics, unit


def sentence(*spec, start=0):
    """Words of one sentence from (text, lemma, upos, head, deprel[, feats]); offsets as if the
    words were joined by single spaces from `start`."""
    words, pos = [], start
    for n, (text, lemma, upos, head, deprel, *feats) in enumerate(spec, 1):
        words.append({"id": n, "text": text, "lemma": lemma, "upos": upos, "feats": feats[0] if feats else None,
                      "head": head, "deprel": deprel, "start": pos, "end": pos + len(text)})
        pos += len(text) + 1
    return words


def by_lemma(found):
    return {e["lemma"]: e for e in found}


def roles(event):
    return [(a["role"], a["lemma"], a["inherited"]) for a in event["args"]]


class ExtractionTests(unittest.TestCase):
    def test_passive_subjects_are_objects_and_agents_subjects(self):
        words = sentence(("Abel", "Abel", "PROPN", 3, "nsubj:pass"), ("was", "be", "AUX", 3, "aux:pass", "Tense=Past"),
                         ("slain", "slay", "VERB", 0, "root", "VerbForm=Part|Voice=Pass"), ("by", "by", "ADP", 5, "case"),
                         ("Cain", "Cain", "PROPN", 3, "obl:agent"), ("in", "in", "ADP", 8, "case"),
                         ("the", "the", "DET", 8, "det"), ("field", "field", "NOUN", 3, "obl"))
        chain = {(0, 4): 2, (18, 22): 1}
        [e] = events.extract([words], lambda a, b: chain.get((a, b)))
        self.assertEqual((e["lemma"], e["text"], e["start"], e["end"]), ("slay", "slain", 9, 14))
        self.assertEqual(roles(e), [("obj", "Abel", False), ("subj", "Cain", False), ("obl:in", "field", False)])
        self.assertEqual([a["chain"] for a in e["args"]], [2, 1, None])
        self.assertEqual((e["features"]["voice"], e["features"]["tense"], e["features"]["polarity"]),
                         ("passive", "Past", "positive"))

    def test_negation_conjuncts_and_their_inherited_subjects(self):
        words = sentence(("Cain", "Cain", "PROPN", 4, "nsubj"), ("did", "do", "AUX", 4, "aux", "Tense=Past"),
                         ("not", "not", "PART", 4, "advmod"), ("slay", "slay", "VERB", 0, "root"),
                         ("Abel", "Abel", "PROPN", 4, "obj"), ("but", "but", "CCONJ", 7, "cc"),
                         ("fled", "flee", "VERB", 4, "conj"), ("and", "and", "CCONJ", 9, "cc"),
                         ("hid", "hide", "VERB", 4, "conj"))
        found = by_lemma(events.extract([words]))
        self.assertEqual(found["slay"]["features"]["polarity"], "negative")
        self.assertEqual(found["slay"]["features"]["modal"], [])
        self.assertEqual(roles(found["flee"]), [("subj", "Cain", True)])
        self.assertEqual(roles(found["hide"]), [("subj", "Cain", True)])
        self.assertEqual(found["flee"]["links"], [{"rel": "conj", "to": 0, "mark": ["but"]}])
        self.assertEqual(found["flee"]["features"]["polarity"], "positive")

    def test_controlled_verbs_take_the_governors_object(self):
        words = sentence(("God", "God", "PROPN", 2, "nsubj"), ("commanded", "command", "VERB", 0, "root"),
                         ("Noah", "Noah", "PROPN", 2, "obj"), ("to", "to", "PART", 5, "mark"),
                         ("build", "build", "VERB", 2, "xcomp"), ("an", "a", "DET", 7, "det"),
                         ("ark", "ark", "NOUN", 5, "obj"))
        found = by_lemma(events.extract([words]))
        self.assertEqual(roles(found["build"]), [("subj", "Noah", True), ("obj", "ark", False)])
        self.assertEqual(found["build"]["links"], [{"rel": "xcomp", "to": 0, "mark": ["to"]}])

    def test_copular_predicates_clause_links_modals_and_openings(self):
        first = sentence(("And", "and", "CCONJ", 5, "cc"), ("Noah", "Noah", "PROPN", 5, "nsubj"),
                         ("was", "be", "AUX", 5, "cop"), ("a", "a", "DET", 5, "det"),
                         ("farmer", "farmer", "NOUN", 0, "root"))
        second = sentence(("When", "when", "SCONJ", 3, "mark"), ("waters", "water", "NOUN", 3, "nsubj"),
                          ("fell", "fall", "VERB", 6, "advcl"), ("Noah", "Noah", "PROPN", 6, "nsubj"),
                          ("shall", "shall", "AUX", 6, "aux"), ("weep", "weep", "VERB", 0, "root"), start=30)
        found = events.extract([first, second])
        self.assertEqual([e["lemma"] for e in found], ["farmer", "fall", "weep"])
        self.assertTrue(found[0]["features"]["copula"])
        self.assertEqual(found[0]["features"]["lead"], "and")
        self.assertEqual(roles(found[0]), [("subj", "Noah", False)])
        # Links index the whole text's events.
        self.assertEqual(found[1]["links"], [{"rel": "advcl", "to": 2, "mark": ["when"]}])
        self.assertEqual(found[2]["features"]["modal"], ["shall"])
        self.assertIsNone(found[2]["features"]["lead"])


def story(units, names, verbs, negate=(), swap=()):
    """One 'Subject verb Object.' sentence per unit, alternating who acts; verbs in `negate` take
    'not', those in `swap` exchange the two participants."""
    a, b = names
    for n, verb in enumerate(verbs):
        s, o = (a, b) if n % 2 == 0 else (b, a)
        if verb in swap:
            s, o = o, s
        units.append(f"{s} {'not ' if verb in negate else ''}{verb} {o}.")
    return units


class FakeParser:
    """Parses 'Name [not] verb Name.' sentences in UD form; within a block every capitalized
    name is one coreference chain and a named entity."""

    name, languages = "fake-parser", {"en"}
    SENTENCE = re.compile(r"([A-Z][a-z]+) (not )?([a-z]+) ([A-Z][a-z]+)\.")

    def descriptor(self):
        return {"extractor": self.name}

    def annotate(self, texts):
        out = []
        for text in texts:
            sentences, chains, entities = [], {}, []
            for m in self.SENTENCE.finditer(text):
                spans = [(m.start(i), m.end(i)) for i in (1, 2, 3, 4)]
                words = [{"text": m.group(1), "lemma": m.group(1), "upos": "PROPN", "deprel": "nsubj"},
                         {"text": "not", "lemma": "not", "upos": "PART", "deprel": "advmod"},
                         {"text": m.group(3), "lemma": m.group(3), "upos": "VERB", "deprel": "root"},
                         {"text": m.group(4), "lemma": m.group(4), "upos": "PROPN", "deprel": "obj"}]
                kept = [(w, s) for w, s in zip(words, spans) if s[0] >= 0]
                verb = [w for w, _ in kept].index(words[2]) + 1
                sentences.append([{**w, "id": n, "head": 0 if w is words[2] else verb, "feats": None,
                                   "start": s[0], "end": s[1] - (1 if w is words[1] else 0)}
                                  for n, (w, s) in enumerate(kept, 1)])
                for i in (1, 4):
                    chains.setdefault(m.group(i), []).append((m.start(i), m.end(i)))
                    entities.append((m.start(i), m.end(i), "PERSON"))
            out.append({"entities": entities, "chains": list(chains.values()),
                        "proper": [(a, b) for a, b, _ in entities], "sentences": sentences})
        return out


VERBS = ["leave", "deceive", "take", "plague", "rebuke", "send", "bless", "dwell", "dig", "quarrel", "swear", "depart"]


class ReadTests(unittest.TestCase):
    def setUp(self):
        self.db = corpus.connect(":memory:")
        self.addCleanup(self.db.close)
        texts = story([], ("Abram", "Pharaoh"), VERBS[:4], negate=("take",))
        self.db.execute("INSERT INTO editions(id,work,tradition,language,url) VALUES('g','w','t','en','x')")
        self.db.executemany("INSERT INTO units(id,edition_id,pos,ref,text,section) VALUES(?,?,?,?,?,?)",
                            [(f"g/{i}", "g", i, str(i), t, "1") for i, t in enumerate(texts)])
        self.units = [{"id": f"g/{i}", "section": "1", "text": t} for i, t in enumerate(texts)]
        self.run = self.db.execute("INSERT INTO runs(stage,scope,fingerprint,params,inputs,started) "
                                   "VALUES('entities','g','f','{}','{}','t')").lastrowid

    def test_events_are_placed_in_units_with_their_participants(self):
        chains, mentions, found, stats = read(self.units, FakeParser(), max_chars=200)
        self.assertEqual(stats["events"], 4)
        self.assertEqual([(e["id"], e["unit"], e["lemma"]) for e in found],
                         [(1, "g/0", "leave"), (2, "g/1", "deceive"), (3, "g/2", "take"), (4, "g/3", "plague")])
        labels = {c["id"]: c["label"] for c in chains}
        self.assertEqual([(a["role"], labels[a["chain"]]) for a in found[1]["args"]],
                         [("subj", "Pharaoh"), ("obj", "Abram")])
        self.assertEqual(found[2]["features"]["polarity"], "negative")
        self.assertEqual(self.units[2]["text"][found[2]["start"]:found[2]["stop"]], "take")
        recorder = Recorder(self.db, self.run)
        recorder.participants("g", chains, mentions)
        recorder.events("g", found)
        stored = self.db.execute("SELECT count(*) FROM events WHERE run=?", (self.run,)).fetchone()[0]
        self.assertEqual(stored, 4)

    def test_the_recorder_holds_events_to_the_text_and_the_chains(self):
        chains, mentions, found, _ = read(self.units, FakeParser(), max_chars=200)
        recorder = Recorder(self.db, self.run)
        recorder.participants("g", chains, mentions)
        bad = [{**found[0], "text": "leaves"}]
        with self.assertRaises(ContractError):
            recorder.events("g", bad)
        with self.assertRaises(ContractError):
            recorder.events("g", [{**found[0], "args": [{**found[0]["args"][0], "chain": 99}]}])
        with self.assertRaises(ContractError):
            recorder.events("g", [{**found[0], "links": [{"rel": "conj", "to": 7, "mark": []}]}])
        with self.assertRaises(ContractError):
            recorder.events("g", list(reversed(found)))


def make(lemma, subj, obj, n, unit="u", polarity="positive", mood=None):
    """An event dict as the entities stage records it, with chains for both participants."""
    args = [{"role": "subj", "lemma": "s", "text": "s", "chain": subj, "inherited": False, "unit": unit, "start": 0,
             "stop": 1}, {"role": "obj", "lemma": "o", "text": "o", "chain": obj, "inherited": False, "unit": unit,
                          "start": 0, "stop": 1}]
    return {"id": n, "unit": f"{unit}{n}", "start": 0, "stop": 1, "lemma": lemma, "text": lemma,
            "features": {"polarity": polarity, "mood": mood, "modal": [], "tense": "Past", "lead": None},
            "args": [a for a in args if a["chain"] is not None], "links": []}


def telling(verbs, a, b, swap=(), negate=()):
    out = []
    for n, verb in enumerate(verbs):
        s, o = (a, b) if n % 2 == 0 else (b, a)
        if verb in swap:
            s, o = o, s
        out.append(make(verb, s, o, n, polarity="negative" if verb in negate else "positive"))
    return out


class NarrativeTests(unittest.TestCase):
    def setUp(self):
        # Two protagonists repeatedly go through 'leave, deceive, plague, rebuke' in many documents;
        # 'slay' and 'kill' never meet but keep the same company.
        self.docs = [telling(["leave", "deceive", "plague", "rebuke"], 2 * k, 2 * k + 1) for k in range(6)]
        self.docs += [telling(["meet", "slay", "bury"], 100 + k, 200 + k) for k in range(3)]
        self.docs += [telling(["meet", "kill", "bury"], 300 + k, 400 + k) for k in range(3)]
        self.model = narrative.Model.count(self.docs, ["subj", "obj"], window=4)

    def test_counts_give_positive_association_and_order(self):
        a, b = ("leave", "subj"), ("deceive", "obj")
        self.assertGreater(self.model.pmi(a, b), 0)
        self.assertEqual(self.model.pmi(a, ("bury", "subj")), 0.0)
        self.assertGreater(self.model.precedes(a, ("rebuke", "obj")), 0.5)
        self.assertLess(self.model.precedes(("rebuke", "obj"), a), 0.5)

    def test_rows_round_trip(self):
        again = narrative.Model.from_rows(*self.model.rows())
        self.assertEqual(again.pairs, self.model.pairs)
        self.assertAlmostEqual(again.pmi(("leave", "subj"), ("plague", "subj")),
                               self.model.pmi(("leave", "subj"), ("plague", "subj")))

    def test_chains_are_induced_in_narrated_order_and_predict_held_out_slots(self):
        params = {**recipe.NARRATIVE, "min_count": 3, "min_pair": 2, "min_score": 0.0, "min_size": 3}
        chains = self.model.induce(params)
        lemmas = [[s[0] for s in c["slots"]] for c in chains]
        self.assertTrue(any(lemma[:4] == ["leave", "deceive", "plague", "rebuke"] for lemma in lemmas), lemmas)
        held = [telling(["leave", "deceive", "plague", "rebuke"], 900, 901)]
        ranks = narrative.cloze_ranks(self.model, held, ["subj", "obj"], window=4)
        self.assertTrue(all(r is not None and r <= 4 for r in ranks), ranks)
        leaving = next(c for c in chains if ["leave", "subj"] in c["slots"])
        found = narrative.instances(leaving["slots"], held[0], ["subj", "obj"], 3)
        self.assertEqual(found, [(900, [0, 1, 2, 3])])

    def test_predicates_in_the_same_company_are_similar(self):
        similar = self.model.similarity()
        self.assertEqual(self.model.count_of(("slay", "subj"), ("kill", "subj")), 0)
        self.assertGreater(similar("slay", "kill"), similar("slay", "deceive"))
        self.assertEqual(similar("slay", "slay"), 1.0)
        self.assertEqual(similar.nearest("slay")[0][0], "kill")


class AnalogyTests(unittest.TestCase):
    params = {**recipe.ANALOGY, "min_events": 2}

    def test_sequences_align_in_order_with_a_one_to_one_participant_mapping(self):
        left = telling(["deceive", "take", "plague", "rebuke"], 1, 2)
        right = telling(["leave", "deceive", "take", "plague", "rebuke"], 7, 8)
        # The right telling starts one step earlier, so its roles alternate the other way.
        right = [make(e["lemma"], *((8, 7) if n % 2 == 0 else (7, 8)), n) for n, e in enumerate(right)]
        found = analogy.align(left, right, narrative.exact, self.params)
        self.assertEqual([p[:2] for p in found["pairs"]], [[0, 1], [1, 2], [2, 3], [3, 4]])
        self.assertEqual({m[0]: m[1] for m in found["mapping"]}, {1: 7, 2: 8})
        self.assertTrue(found["converged"])
        self.assertEqual(found["coverage"], [1.0, 0.8])
        self.assertIsNone(analogy.align(left[:1], right, narrative.exact, self.params))

    def test_differences_are_structural_and_cited_on_both_sides(self):
        verbs = ["leave", "deceive", "take", "plague", "rebuke", "send"]
        left = telling(verbs, 1, 2)
        right = telling(verbs[:3] + ["dig"] + verbs[3:], 7, 8, swap=("plague",), negate=("take",))
        found = recipe.compare(left, right, narrative.exact, self.params)
        kinds = [d["kind"] for d in found["differences"]]
        self.assertIn("polarity", kinds)
        self.assertIn("reversal", kinds)
        self.assertIn("omission", kinds)
        omission = next(d for d in found["differences"] if d["kind"] == "omission")
        self.assertEqual((omission["side"], [c["lemma"] for c in omission["right"]]), ("right", ["dig"]))
        polarity = next(d for d in found["differences"] if d["kind"] == "polarity")
        self.assertEqual((polarity["left"][0]["lemma"], polarity["right"][0]["lemma"]), ("take", "take"))
        self.assertEqual(found["aligned"][0]["left"]["lemma"], found["aligned"][0]["right"]["lemma"])
        self.assertNotIn("matrix", found)
        json.dumps(found)

    def test_a_different_ending_is_a_continuation(self):
        left = telling(["leave", "deceive", "take", "bless"], 1, 2)
        right = telling(["leave", "deceive", "take", "curse", "slay"], 7, 8)
        found = recipe.compare(left, right, narrative.exact, self.params)
        tail = [d for d in found["differences"] if d["kind"] == "continuation"]
        self.assertEqual([[c["lemma"] for c in tail[0][side]] for side in ("left", "right")],
                         [["bless"], ["curse", "slay"]])

    def test_relations_retrieve_other_editions_and_control_order(self):
        verbs = ["leave", "deceive", "take", "plague", "rebuke", "send", "bless", "dwell"]
        subjects = [("a1", "a", telling(verbs, 1, 2)), ("a2", "a", telling(verbs, 3, 4)),
                    ("b1", "b", telling(verbs, 7, 8)), ("b2", "b", telling(["dig", "swear", "quarrel"], 5, 6))]
        found = recipe.relational(subjects, narrative.exact, {**recipe.RELATIONS, "max_df": 1.0},
                                  {**self.params, "min_events": 3})
        self.assertEqual(sorted((f["left"], f["right"]) for f in found), [("a1", "b1"), ("a2", "b1")])
        self.assertTrue(all(f["p"] is not None and f["shuffled"]["null"] == 20 for f in found))
        json.dumps(found)


class CalibrationTests(unittest.TestCase):
    def test_the_extreme_value_tail_is_not_floored_by_the_null_size(self):
        null = np.random.default_rng(0).gumbel(2.0, 0.5, 20)
        far = calibration.gumbel(12.0, null)
        self.assertLess(far["p"], 1 / 21)
        self.assertGreater(calibration.gumbel(float(np.median(null)), null)["p"], 0.3)
        self.assertIsNone(calibration.gumbel(1.0, [0.0] * 5)["p"])


class DiscourseTests(unittest.TestCase):
    def test_marks_name_tense_mood_speakers_and_openings(self):
        said = make("say", 1, None, 1, unit="v")
        spoken = {**make("go", 2, None, 2, unit="v"), "links": [{"rel": "ccomp", "to": 1, "mark": ["that"]}]}
        said["features"]["lead"] = "then"
        spoken["features"]["mood"] = "Imp"
        marks = events.marks([said, spoken])
        self.assertIn(("v1", "speaker:1"), marks)
        self.assertIn(("v1", "lead:then"), marks)
        self.assertIn(("v2", "mood:Imp"), marks)
        self.assertNotIn(("v2", "speaker:2"), marks)


class EventStageTests(unittest.TestCase):
    """entities records events; schemas counts them across editions; relations and contrast
    align event sequences of compositions and discovered parallels."""

    def setUp(self):
        self.db = corpus.connect(":memory:")
        self.addCleanup(self.db.close)
        rng = np.random.default_rng(5)
        centres = topics(rng, 40)
        shared = [unit(rng, c, 0.15) for c in centres[:12]]
        filler = ["dig", "swear", "quarrel", "depart", "dwell", "bless"] * 3
        texts = {"a": story(story([], ("Lot", "Laban"), filler[:12]), ("Abram", "Pharaoh"), VERBS)
                 + story([], ("Lot", "Laban"), filler[:6]),
                 "b": story(story([], ("Esau", "Jacob"), filler[6:12]), ("Isaac", "Abimelech"), VERBS,
                            negate=("take",)) + story([], ("Esau", "Jacob"), filler[:4])}
        vectors = {"a": [unit(rng, c) for c in centres[12:24]] + shared + [unit(rng, c) for c in centres[24:30]],
                   "b": [unit(rng, c) for c in centres[30:36]] + shared + [unit(rng, c) for c in centres[36:40]]}
        self.seqs = {e: sequence(e, vectors[e], texts[e]) for e in ("a", "b")}
        for e, seq in self.seqs.items():
            self.db.execute("INSERT INTO editions(id,work,tradition,language,url) VALUES(?,?,?,'en',?)",
                            (e, e, e, f"https://example.invalid/{e}"))
            self.db.executemany("INSERT INTO units(id,edition_id,pos,ref,text,section) VALUES(?,?,?,?,?,?)",
                                [(u, e, i, str(i), t, "s") for i, (u, t) in enumerate(zip(seq.units, seq.texts))])
        run = self.db.execute("INSERT INTO runs(stage,scope,fingerprint,params,inputs,started) "
                              "VALUES('neighbors','unit','f','{}','{}','t')").lastrowid
        a, b = self.seqs["a"], self.seqs["b"]
        best = a.vectors @ b.vectors.T
        self.db.executemany("INSERT INTO edges VALUES(?,?,'semantic neighbor','',?,'m','neighbors','unit',?)",
                            [(a.units[i], b.units[int(best[i].argmax())], float(best[i].max()), run)
                             for i in range(len(a))])
        self.db.commit()
        self.embedded = {"a": "va", "b": "vb"}
        settings = {"NARRATIVE": {**recipe.NARRATIVE, "min_count": 2, "min_score": 0.0},
                    "ANALOGY": {**recipe.ANALOGY, "similarity": "exact"},
                    "RELATIONS": {**recipe.RELATIONS, "max_df": 1.0, "k": 10}}
        for name, value in settings.items():
            target = patch.object(recipe, name, value)
            target.start()
            self.addCleanup(target.stop)

    def build(self):
        build = Build(self.db, ["a", "b"], ("entities", "threads", "compose", "schemas", "parallels", "contrast",
                                            "relations"), log=lambda *_: None, extractor=FakeParser())
        with patch.object(Build, "sequence", lambda self_, e: self.seqs[e]), \
                patch.object(Build, "native", lambda self_, e: True):
            for e in ("a", "b"):
                build.entities(e)
                build.threads(e)
                build.compose(e, self.embedded)
            build.schemas()
            build.parallels(self.embedded)
            build.contrast()
            build.relations()
        return build

    def test_stages_record_events_schemas_relations_and_contrast(self):
        build = self.build()
        self.assertEqual([p[0] for p in build.plan if p[0] in ("schemas", "contrast", "relations")],
                         ["schemas", "contrast", "relations"])
        self.assertEqual(self.db.execute("SELECT count(*) FROM events").fetchone()[0],
                         sum(len(s) for s in self.seqs.values()))
        self.assertGreater(self.db.execute("SELECT count(*) FROM schemas").fetchone()[0], 0)
        served = compositions.events(self.db, "a/12")
        self.assertEqual([(e["lemma"], [a["label"] for a in e["args"]]) for e in served],
                         [("leave", ["Abram", "Pharaoh"])])
        # The shared telling relates across editions, mapping Abram to Isaac and Pharaoh to Abimelech.
        relations = [json.loads(r[0]) for r in self.db.execute("SELECT output FROM analyses WHERE task='relation'")]
        mapped = {(f["labels"][0][str(l)], f["labels"][1][str(r)]) for f in relations for l, r, _ in f["mapping"]}
        self.assertIn(("Abram", "Isaac"), mapped)
        self.assertIn(("Pharaoh", "Abimelech"), mapped)
        edge = self.db.execute("SELECT src FROM edges WHERE kind=?", (pipeline.RELATIONAL,)).fetchone()
        self.assertTrue(compositions.describe(self.db, edge["src"])["relations"])
        # Each discovered parallel's contrast is served with its alignment; the negated 'take' shows.
        contrasts = [json.loads(r[0]) for r in self.db.execute("SELECT output FROM analyses WHERE task='contrast'")]
        self.assertTrue(contrasts)
        self.assertTrue(any(d["kind"] == "polarity" and d["left"][0]["lemma"] == "take"
                            for c in contrasts for d in c["differences"]))
        parallel = self.db.execute("SELECT src FROM edges WHERE kind=?", (pipeline.PARALLEL,)).fetchone()
        detail = compositions.describe(self.db, parallel["src"])["parallels"][0]
        self.assertIsNotNone(compositions.alignment(self.db, detail["run"], detail["alignment"])["contrast"])
        again = self.build()
        self.assertEqual(again.plan, [])


if __name__ == "__main__":
    unittest.main()
