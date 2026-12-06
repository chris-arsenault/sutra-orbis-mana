"""Regression tests for generic analysis-unit cleaning/normalization, discourse profiling,
fixed syntactic-head entity linking, epithet-verb filtering, and discrete actor discovery."""

import unittest

from . import analysis_units, entities
from .discovery import actors, discourse, events
from .test_events import sentence


class AnalysisUnitsTests(unittest.TestCase):
    def test_clean_text_strips_brackets_footnotes_and_hyphen_wraps(self):
        raw = "Insubor-\ndinate (but) [I] walked to husband.50 and (2)Words of G-d, Nu,(8) […] …"
        cleaned = analysis_units.clean_text(raw)
        self.assertIn("Insubordinate", cleaned)
        self.assertIn("but I walked to husband.", cleaned)
        self.assertNotIn("husband.50", cleaned)
        self.assertNotIn("(2)", cleaned)
        self.assertNotIn("(8)", cleaned)
        self.assertIn("God", cleaned)
        self.assertNotIn("…", cleaned)

    def test_quarantines_headings_notes_and_lacuna_fragments(self):
        raw_units = [
            {"id": "u1", "pos": 0, "section": "s1", "ref": "1", "text": "THE PRIMORDIAL WORLD"},
            {"id": "u2", "pos": 1, "section": "s1", "ref": "2", "text": "Note."},
            {"id": "u3", "pos": 2, "section": "s1", "ref": "3", "text": "… […]"},
            {"id": "u4", "pos": 3, "section": "s1", "ref": "4", "text": "And the waters receded from the earth after forty days and nights."},
        ]
        out, quar, _ = analysis_units.normalize_edition("test-ed", raw_units)
        self.assertEqual([q["reason"] for q in quar], ["heading", "heading", "lacuna_only"])
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["source_unit_ids"], ["u4"])

    def test_merges_fine_lines_to_sentence_boundaries(self):
        lines = [
            {"id": f"u{i}", "pos": i, "section": "XI", "ref": str(i + 1), "text": t}
            for i, t in enumerate([
                "I brought out a dove,",
                "setting it free over the waters,",
                "off went the dove across the deep.",
                "No perch was available for it,",
                "so it came back to me on the boat.",
            ])
        ]
        out, _, stats = analysis_units.normalize_edition("gilg", lines)
        self.assertEqual(stats["mode"], "merge_fine")
        self.assertEqual(len(out), 2)
        self.assertEqual(out[0]["source_unit_ids"], ["u0", "u1", "u2"])
        self.assertEqual(out[0]["ref_span"], "1..3")
        self.assertEqual(out[1]["source_unit_ids"], ["u3", "u4"])

    def test_splits_coarse_page_units_preserving_source_id(self):
        sents = [f"Sentence number {i} tells how the messenger crossed the river and spoke to the elders in the city." for i in range(12)]
        raw_units = [{"id": "p1", "pos": 0, "section": "1", "ref": "p. 1 ¶1", "text": " ".join(sents)}]
        out, _, stats = analysis_units.normalize_edition("coarse-ed", raw_units)
        self.assertEqual(stats["mode"], "split_coarse")
        self.assertGreater(len(out), 2)
        self.assertTrue(all(u["source_unit_ids"] == ["p1"] for u in out))
        self.assertTrue(out[0]["ref_span"].endswith("#1"))


class DiscourseTests(unittest.TestCase):
    def test_separates_catalogue_narrative_aphorism_and_invocation(self):
        catalogue = [
            {"edition_id": "g", "ref_span": str(i), "text": f"And Person{i} lived thirty years and begat Son{i} and lived four hundred years and begat sons and daughters."}
            for i in range(5)
        ]
        narrative = [
            {"edition_id": "n", "ref_span": str(i), "text": t}
            for i, t in enumerate([
                "Then Noah opened the window of the ark which he had built.",
                "He sent forth a raven, and it flew across the waters.",
                "After seven days he sent out a dove from the boat.",
                "The dove returned in the evening carrying a freshly plucked olive leaf.",
                "Noah removed the covering and saw that the ground had dried.",
            ])
        ]
        aphorism = [
            {"edition_id": "a", "ref_span": str(i), "text": t}
            for i, t in enumerate([
                "He who conquers himself is greater than one who conquers a thousand men.",
                "The wise person does not cling to anger or seek revenge.",
                "Whoever watches over his own mind is free from sorrow.",
                "One who knows the truth is calm and never disturbed by praise.",
                "Better is a single quiet word than a thousand hollow verses.",
            ])
        ]
        invocation = [
            {"edition_id": "inv", "ref_span": str(i), "text": t}
            for i, t in enumerate([
                "My hair is that of Nu, O Great One of Heaven.",
                "My eyes are those of Hathor; I stand before thee in purity.",
                "My arms are the strength of my lord; I praise my creator.",
                "My feet walk my path; I bring my offering to thee.",
                "O Radiant One, hear my voice and guard my soul.",
            ])
        ]
        self.assertEqual(discourse.profile_spans(catalogue, window=5)[0]["mode"], "catalogue")
        self.assertEqual(discourse.profile_spans(narrative, window=5)[0]["mode"], "narrative")
        self.assertEqual(discourse.profile_spans(aphorism, window=5)[0]["mode"], "aphorism")
        self.assertEqual(discourse.profile_spans(invocation, window=5)[0]["mode"], "invocation")


class EntitiesAndActorsTests(unittest.TestCase):
    def test_syntactic_head_prevents_sons_of_god_merging_with_god(self):
        # "the sons of God saw..." has syntactic head 'sons' (NOUN), NOT 'God' (PROPN).
        s1 = sentence(
            ("the", "the", "DET", 2, "det"),
            ("sons", "son", "NOUN", 5, "nsubj"),
            ("of", "of", "ADP", 4, "case"),
            ("God", "God", "PROPN", 2, "nmod"),
            ("saw", "see", "VERB", 0, "root"),
            ("Noah", "Noah", "PROPN", 5, "obj"),
        )
        # Span "the sons of God" = [0, 15); span "God" = [12, 15)
        text = "the sons of God saw Noah"
        self.assertEqual(entities._names(0, 15, [(12, 15)], text, [s1]), "")
        self.assertEqual(entities._names(12, 15, [(12, 15)], text, [s1]), "god")

    def test_actions_filters_copulas_and_mythic_epithet_verbs(self):
        fake_events = [
            {"lemma": "flesh", "text": "flesh", "start": 10, "end": 15, "features": {"copula": True}, "args": []},
            {"lemma": "bear", "text": "Borne", "start": 12, "end": 17, "features": {"copula": False, "verb_form": "Part"}, "args": [{"role": "obj", "text": "Children"}]},
            {"lemma": "send", "text": "sent", "start": 8, "end": 12, "features": {"copula": False, "verb_form": "Fin"}, "args": [{"role": "subj", "text": "Noah"}]},
        ]
        self.assertEqual([e["lemma"] for e in events.actions(fake_events)], ["send"])
        self.assertEqual([e["lemma"] for e in events.states(fake_events)], ["flesh"])

    def test_build_actors_merges_across_editions_by_canonical_head(self):
        ed1 = {
            "edition_id": "mark",
            "chains": [
                {"id": 1, "label": "Jesus", "type": "PERSON", "evidence": {"names": ["jesus"]}},
                {"id": 2, "label": "John", "type": "PERSON", "evidence": {"names": ["john"]}},
            ],
            "mentions": [
                ("m1", 0, 5, 1, "Jesus", "PERSON"),
                ("m2", 0, 2, 1, "he", None),
                ("m1", 10, 14, 2, "John", "PERSON"),
            ],
            "events": [
                {"lemma": "heal", "text": "healed", "start": 6, "end": 12, "features": {"copula": False},
                 "args": [{"role": "subj", "lemma": "Jesus", "text": "Jesus", "chain": 1, "inherited": False}]},
            ],
            "appositions": [("Jesus", "the Nazarene")],
        }
        ed2 = {
            "edition_id": "matt",
            "chains": [
                {"id": 9, "label": "Jesus", "type": "PERSON", "evidence": {"names": ["jesus"]}},
            ],
            "mentions": [
                ("mt1", 0, 5, 9, "Jesus", "PERSON"),
            ],
            "events": [
                {"lemma": "teach", "text": "taught", "start": 6, "end": 12, "features": {"copula": False},
                 "args": [{"role": "subj", "lemma": "Jesus", "text": "Jesus", "chain": 9, "inherited": False}]},
            ],
            "appositions": [],
        }
        found, c2a = actors.build_actors([ed1, ed2])
        self.assertEqual(len(found), 2)
        jesus = found[0]
        self.assertEqual(jesus["label"], "Jesus")
        self.assertEqual(jesus["editions"], ["mark", "matt"])
        self.assertEqual(jesus["mentions"], 3)
        self.assertEqual(jesus["epithets"], ["the Nazarene"])
        self.assertEqual(dict(jesus["agent_verbs"]), {"heal": 1, "teach": 1})
        self.assertEqual(c2a[("mark", 1)], c2a[("matt", 9)])
        self.assertNotEqual(c2a[("mark", 1)], c2a[("mark", 2)])

    def test_extract_concepts_and_compare_structured_surfaces_nominal_overlap(self):
        s_left = sentence(
            ("safe", "safe", "ADJ", 2, "amod"),
            ("refuge", "refuge", "NOUN", 0, "root"),
            ("from", "from", "ADP", 4, "case"),
            ("pain", "pain", "NOUN", 2, "nmod"),
            ("man", "man", "NOUN", 2, "nmod"),
        )
        s_right = sentence(
            ("quiet", "quiet", "ADJ", 2, "amod"),
            ("refuge", "refuge", "NOUN", 0, "root"),
            ("without", "without", "ADP", 4, "case"),
            ("pain", "pain", "NOUN", 2, "nmod"),
        )
        c_left = actors.extract_concepts([s_left])
        c_right = actors.extract_concepts([s_right])
        self.assertNotIn("man", dict(c_left))
        self.assertIn("refuge", dict(c_left))
        cmp = actors.compare_structured(
            {"label": "L", "discourse_mode": "aphorism", "top_verbs": [], "top_states": [("free", 1)],
             "top_concepts": c_left, "top_actors": [], "top_mechanisms": []},
            {"label": "R", "discourse_mode": "exposition", "top_verbs": [], "top_states": [],
             "top_concepts": c_right, "top_actors": [], "top_mechanisms": []},
        )
        self.assertEqual(cmp["shared_concepts"], ["pain", "refuge"])
        self.assertEqual(cmp["left_only_concepts"], ["safe"])
        self.assertEqual(cmp["right_only_concepts"], ["quiet"])


if __name__ == "__main__":
    unittest.main()
