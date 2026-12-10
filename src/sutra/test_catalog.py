"""Unit tests for the 4-level Tradition -> Text -> Version -> Source catalog hierarchy."""

from __future__ import annotations

import unittest

from sutra import catalog
from sutra.initial import INITIAL
from sutra.sources import EDITIONS


class TestCatalogHierarchy(unittest.TestCase):
    def test_all_503_registered_editions_classify_cleanly(self) -> None:
        self.assertGreaterEqual(len(EDITIONS), 500)
        for eid, spec in EDITIONS.items():
            meta = catalog.classify_edition(spec)
            self.assertEqual(meta.source_id, eid)
            self.assertTrue(meta.tradition)
            self.assertTrue(meta.text_id)
            self.assertTrue(meta.text_title)
            self.assertTrue(meta.version_id)
            self.assertTrue(meta.version_label)
            self.assertTrue(meta.canonical_part)

    def test_gilgamesh_24_tablets_collapse_to_one_text_two_versions(self) -> None:
        gilg_rows = [
            {
                "id": eid,
                "tradition": e.tradition,
                "family": e.family,
                "work": e.work,
                "edition": e.edition,
                "language": e.language,
                "readable": 100,
                "indexed": 100,
            }
            for eid, e in EDITIONS.items()
            if eid.startswith("ebl-4-")
        ]
        tree = catalog.build_hierarchy(gilg_rows)
        self.assertEqual(len(tree), 1)
        self.assertEqual(tree[0]["tradition"], "Mesopotamian")
        self.assertEqual(len(tree[0]["texts"]), 1)
        text = tree[0]["texts"][0]
        self.assertEqual(text["title"], "Epic of Gilgamesh")
        self.assertEqual(text["version_count"], 2)
        self.assertTrue(text["has_overlapping_versions"])
        en_ver = next(v for v in text["versions"] if v["id"] == "epic-of-gilgamesh:ebl-en")
        self.assertEqual(en_ver["source_count"], 12)
        self.assertEqual(en_ver["sources"][0]["part_label"], "Tablet I")
        self.assertEqual(en_ver["sources"][-1]["part_label"], "Tablet XII")

    def test_bible_versions_and_cross_tradition_overlap_invariant(self) -> None:
        gen_jps = catalog.classify_edition(EDITIONS["gen-jps"])
        gen_kjv = catalog.classify_edition(EDITIONS["kjva-genesis"])
        gen_wlc = catalog.classify_edition(EDITIONS["wlc-genesis"])
        mark_drc = catalog.classify_edition(EDITIONS["mark"])
        mark_kjv = catalog.classify_edition(EDITIONS["kjva-mark"])
        mark_tr = catalog.classify_edition(EDITIONS["tr-mark"])

        self.assertEqual(gen_jps.text_id, "tanakh")
        self.assertEqual(gen_kjv.text_id, "christian-bible")
        self.assertEqual(gen_jps.canonical_part, "bible:genesis")
        self.assertTrue(catalog.parts_overlap(gen_jps.canonical_part, gen_kjv.canonical_part))
        self.assertTrue(catalog.parts_overlap(gen_jps.canonical_part, gen_wlc.canonical_part))
        self.assertTrue(catalog.parts_overlap(mark_drc.canonical_part, mark_kjv.canonical_part))
        self.assertTrue(catalog.parts_overlap(mark_drc.canonical_part, mark_tr.canonical_part))
        self.assertFalse(catalog.parts_overlap(gen_jps.canonical_part, mark_drc.canonical_part))

    def test_partial_recension_wildcard_overlap(self) -> None:
        edda = catalog.classify_edition(EDITIONS["poetic-edda"])
        vol = catalog.classify_edition(EDITIONS["voluspa-on"])
        maha = catalog.classify_edition(EDITIONS["mahabharata"])
        gita = catalog.classify_edition(EDITIONS["gita-arnold"])
        yasna = catalog.classify_edition(EDITIONS["yasna"])
        av0 = catalog.classify_edition(EDITIONS["avestan-y0to8"])

        self.assertTrue(catalog.parts_overlap(edda.canonical_part, vol.canonical_part))
        self.assertTrue(catalog.parts_overlap(vol.canonical_part, edda.canonical_part))
        self.assertTrue(catalog.parts_overlap(maha.canonical_part, gita.canonical_part))
        self.assertTrue(catalog.parts_overlap(yasna.canonical_part, av0.canonical_part))

    def test_select_primary_sources_deduplicates_all_53_initial_editions(self) -> None:
        init_specs = [EDITIONS[eid] for eid in sorted(INITIAL)]
        chosen = catalog.select_primary_sources(init_specs)
        chosen_ids = {m.source_id for _, m in chosen}

        # Duplicate translations & non-English witnesses of already-covered English parts must be excluded
        self.assertIn("gen-jps", chosen_ids)
        self.assertNotIn("kjva-genesis", chosen_ids)
        self.assertNotIn("wlc-genesis", chosen_ids)
        self.assertIn("mark", chosen_ids)
        self.assertNotIn("kjva-mark", chosen_ids)
        self.assertNotIn("tr-mark", chosen_ids)
        self.assertIn("dn16-en", chosen_ids)
        self.assertNotIn("dn16-pli", chosen_ids)

        # All 12 Gilgamesh English tablets must remain (distinct canonical_parts)
        gilg_chosen = [cid for cid in chosen_ids if cid.startswith("ebl-4-")]
        self.assertEqual(len(gilg_chosen), 12)

        # Zero pairwise overlap among any two chosen primary sources
        parts = [m.canonical_part for _, m in chosen]
        for i, pa in enumerate(parts):
            for pb in parts[i + 1 :]:
                self.assertFalse(catalog.parts_overlap(pa, pb), f"Overlap slipped through: {pa} vs {pb}")


if __name__ == "__main__":
    unittest.main()
