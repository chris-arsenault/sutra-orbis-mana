"""Unit tests for the Databricks-backed reader API (offline in-memory DuckDB fixtures)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import duckdb

from api.handler import lambda_handler
from api.routes import dispatch, format_ref, format_ref_span
from api.store import ReaderStore


def _make_fixture_store(tmp: Path) -> ReaderStore:
    db_path = tmp / "cache.duckdb"
    con = duckdb.connect(str(db_path))
    con.execute("""
        CREATE TABLE silver_editions (
            id VARCHAR, work VARCHAR, tradition VARCHAR, family VARCHAR, edition VARCHAR,
            language VARCHAR, status VARCHAR, rights VARCHAR, url VARCHAR, params VARCHAR,
            pinned_sha256 VARCHAR, artifact_sha256 VARCHAR, source VARCHAR, source_code_sha VARCHAR,
            alignment_key VARCHAR, inventory_records INT, units INT, readable_units INT,
            sections INT, gaps VARCHAR, parsed_at VARCHAR, job_run_id BIGINT
        )
    """)
    con.execute("""
        INSERT INTO silver_editions VALUES
        ('gen-jps', 'Genesis', 'Judaism', 'Torah', 'JPS 1917', 'English', 'complete', 'Public domain',
         'https://example.org/gen', '{}', 'abc', 'sha-gen', 'jps', 'code1', 'gen', 2, 2, 2, 1, NULL, '2026-12-06', 101),
        ('prose-edda', 'Prose Edda', 'Norse', 'Eddas', 'Brodeur 1916', 'English', 'complete', 'Public domain',
         'https://example.org/edda', '{}', 'def', 'sha-edda', 'edda', 'code2', NULL, 2, 2, 2, 1, NULL, '2026-12-06', 101)
    """)
    con.execute("""
        CREATE TABLE silver_units (
            id VARCHAR, edition_id VARCHAR, pos INT, section VARCHAR, ref VARCHAR, text VARCHAR, input_sha VARCHAR
        )
    """)
    con.execute("""
        INSERT INTO silver_units VALUES
        ('gen-jps/11:1', 'gen-jps', 0, 'Chapter 11', '11:1', 'And the whole earth was of one language and of one speech.', 'h1'),
        ('gen-jps/11:4', 'gen-jps', 1, 'Chapter 11', '11:4', 'Come, let us build us a city, and a tower, with its top in heaven.', 'h2'),
        ('prose-edda/1', 'prose-edda', 0, 'Prologue', '1', 'Men built a great tower and their tongues were divided.', 'h3'),
        ('prose-edda/2', 'prose-edda', 1, 'Prologue', '2', 'Then they scattered across the earth.', 'h4')
    """)
    con.execute("CREATE TABLE silver_locators (unit_id VARCHAR, edition_id VARCHAR, locator VARCHAR)")
    con.execute("CREATE TABLE enrichment_translations (input_sha VARCHAR, unit_id VARCHAR, edition_id VARCHAR, translator VARCHAR, instructions VARCHAR, text VARCHAR, translated_on VARCHAR, batch VARCHAR, loaded_at VARCHAR, job_run_id BIGINT)")
    con.execute("CREATE TABLE gold_witness_alignments (alignment_key VARCHAR, src VARCHAR, dst VARCHAR, ref VARCHAR, evidence VARCHAR)")
    con.execute("""
        CREATE TABLE gold_neighbors (
            model VARCHAR, unit_id VARCHAR, edition_id VARCHAR, query_sha VARCHAR,
            rank INT, target_id VARCHAR, target_edition_id VARCHAR, cosine DOUBLE, job_run_id BIGINT
        )
    """)
    con.execute("""
        INSERT INTO gold_neighbors VALUES
        ('qwen3-8b', 'gen-jps/11:1', 'gen-jps', 'h1', 1, 'prose-edda/1', 'prose-edda', 0.88, 102),
        ('qwen3-8b', 'gen-jps/11:4', 'gen-jps', 'h2', 1, 'prose-edda/1', 'prose-edda', 0.91, 102),
        ('qwen3-8b', 'gen-jps/11:4', 'gen-jps', 'h2', 2, 'prose-edda/2', 'prose-edda', 0.72, 102)
    """)
    con.execute("CREATE TABLE enrichment_embedding_meta (model VARCHAR, input_sha VARCHAR, parts INT, tokens BIGINT)")
    con.execute("""
        INSERT INTO enrichment_embedding_meta VALUES
        ('qwen3-8b', 'h1', 1, 12), ('qwen3-8b', 'h2', 1, 15),
        ('qwen3-8b', 'h3', 1, 10), ('qwen3-8b', 'h4', 1, 7)
    """)
    con.execute("CREATE TABLE enrichment_embeddings (input_sha VARCHAR, vector FLOAT[])")
    con.execute("""
        INSERT INTO enrichment_embeddings VALUES
        ('h1', [1.0, 0.0, 0.0, 0.0]),
        ('h2', [0.8, 0.6, 0.0, 0.0]),
        ('h3', [0.9, 0.4359, 0.0, 0.0]),
        ('h4', [0.0, 1.0, 0.0, 0.0])
    """)
    con.execute("CREATE TABLE _meta (key VARCHAR, value VARCHAR)")
    con.execute("INSERT INTO _meta VALUES ('refreshed_at', '2026-12-07T00:00:00Z')")
    con.close()

    disc_path = tmp / "discoveries.json"
    disc_path.write_text(
        json.dumps({
            "generated_at": "2026-12-07T00:00:00Z",
            "pipeline": "r1-dossier-v1",
            "method_summary": "test",
            "counts": {"works": 1, "stories": 1, "resumptions": 0, "dossiers": 1, "dev_dossiers": 1, "held_out_dossiers": 0},
            "works": [
                {
                    "work_key": "gen-jps",
                    "work_title": "Genesis",
                    "tradition": "Judaism",
                    "split": "dev",
                    "edition_ids": ["gen-jps"],
                    "unit_count": 2,
                    "quarantined_count": 0,
                    "story_count": 1,
                    "resumption_count": 0,
                    "stories": [
                        {
                            "id": "story:gen-jps:0",
                            "story_idx": 0,
                            "work_key": "gen-jps",
                            "work_title": "Genesis",
                            "tradition": "Judaism",
                            "split": "dev",
                            "edition_id": "gen-jps",
                            "edition_ids": ["gen-jps"],
                            "ref_span": "11:1..11:4",
                            "mode": "narrative",
                            "unit_count": 2,
                            "word_count": 25,
                            "start_unit_id": "gen-jps/11:1",
                            "end_unit_id": "gen-jps/11:4",
                            "preview": "And the whole earth was of one language...",
                            "dossier_ids": ["dev:A:01:gen-jps--prose-edda"],
                        }
                    ],
                    "resumptions": [],
                }
            ],
            "dossiers": [
                {
                    "id": "dev:A:01:gen-jps--prose-edda",
                    "split": "dev",
                    "track": "A_ordered_narrative",
                    "score": 1.25,
                    "ratio": 2.1,
                    "null_mean": 0.6,
                    "null_max": 0.8,
                    "n_pairs": 4,
                    "left": {
                        "work_key": "gen-jps",
                        "work_title": "Genesis",
                        "tradition": "Judaism",
                        "edition_id": "gen-jps",
                        "span": "11:1..11:4",
                        "mode": "narrative",
                        "start_unit_id": "gen-jps/11:1",
                        "end_unit_id": "gen-jps/11:4",
                        "story_id": "story:gen-jps:0",
                        "parsed_words": 25,
                        "units": [{"id": "gen-jps::a1", "ref": "11:1", "text": "One speech.", "words": 2, "source_unit_id": "gen-jps/11:1", "source_unit_ids": ["gen-jps/11:1"]}],
                    },
                    "right": {
                        "work_key": "prose-edda",
                        "work_title": "Prose Edda",
                        "tradition": "Norse",
                        "edition_id": "prose-edda",
                        "span": "1..2",
                        "mode": "narrative",
                        "start_unit_id": "prose-edda/1",
                        "end_unit_id": "prose-edda/2",
                        "story_id": None,
                        "parsed_words": 20,
                        "units": [{"id": "prose-edda::a1", "ref": "1", "text": "Great tower.", "words": 2, "source_unit_id": "prose-edda/1", "source_unit_ids": ["prose-edda/1"]}],
                    },
                    "aligned_pairs": [],
                    "synopsis": {
                        "headline": "A hubristic tower triggers the confusion of tongues",
                        "summary": "Genesis 11 and the Prose Edda prologue both describe humanity building a sky-reaching tower and having its unified speech divided.",
                        "why_matched": "Ordered narrative alignment matched the step-by-step sequence of tower construction, divine intervention, and linguistic scattering.",
                        "key_difference": "Genesis frames the tower as a rebellion against God's command to fill the earth, whereas Snorri presents it as post-flood euhemeristic history.",
                        "display_only": True,
                        "generated_by": "test-fixture",
                    },
                    "comparison": {
                        "shared_concepts": ["tower", "earth"],
                        "left_actors": [{"label": "Lord", "mentions": 2, "epithets": [], "does": ["scatter"], "undergoes": [], "states": []}],
                        "right_actors": [{"label": "Zoroaster", "mentions": 1, "epithets": [], "does": ["build"], "undergoes": [], "states": []}],
                    },
                }
            ],
            "archetypes": [
                {
                    "id": "arch:moral:01",
                    "lens": "moral",
                    "method": "symmetric_nmf",
                    "display_title": "Primordial Creation",
                    "display_only_title": True,
                    "n_traditions": 3,
                    "traditions": ["Judaism", "Mesoamerican", "Norse"],
                    "n_stories": 3,
                    "density": None,
                    "mean_weight": None,
                    "signature": {"shared_moral": ["qual:good(3T)"], "shared_actions": [], "shared_objects": [], "shared_concepts": ["light(3T)"]},
                    "members": [
                        {
                            "story_id": "story:gen-jps:0",
                            "tradition": "Judaism",
                            "work_key": "gen-jps",
                            "work_title": "Genesis",
                            "edition_id": "gen-jps",
                            "ref_span": "11:1..11:4",
                            "start_unit_id": "gen-jps/11:1",
                            "end_unit_id": "gen-jps/11:4",
                            "mode": "narrative",
                            "weight": 0.9,
                            "agents": ["God"],
                            "places_objects": ["tower"],
                            "moral_qualities": ["good"],
                            "excerpt": "And the whole earth was of one language...",
                        }
                    ],
                }
            ],
            "tradition_map": {
                "traditions": ["Judaism", "Norse"],
                "lenses": {
                    "moral": {
                        "n_components": 1,
                        "top_tradition_pairs": [["Judaism", "Norse", 0.9]],
                        "tradition_groups": {"1": ["Judaism", "Norse"]},
                        "affinity_matrix": [[1.0, 0.9], [0.9, 1.0]],
                    }
                },
                "cross_lens_divergences": [],
            },
        }),
        encoding="utf-8",
    )

    return ReaderStore(
        cache_path=db_path,
        discoveries_path=disc_path,
        comparisons_dir=tmp / "comparisons",
        offline=True,
    )


class ReaderApiTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.store = _make_fixture_store(Path(self._tmp.name))

    def tearDown(self):
        if self.store._local_con is not None:
            self.store._local_con.close()
        self._tmp.cleanup()

    def test_catalog_sections_units_search(self):
        cat = dispatch(self.store, "/api/catalog", {})
        self.assertEqual(len(cat["editions"]), 2)
        self.assertEqual(sum(1 for t in cat["traditions"] if t["text_count"] > 0), 2)
        jud = next(t for t in cat["traditions"] if t["tradition"] == "Judaism")
        self.assertEqual(jud["texts"][0]["title"], "Hebrew Bible (Tanakh)")
        self.assertEqual(jud["texts"][0]["versions"][0]["sources"][0]["canonical_part"], "bible:genesis")
        gen = next(e for e in cat["editions"] if e["id"] == "gen-jps")
        self.assertEqual(gen["indexed"], 2)
        self.assertEqual(gen["split"], "dev")

        secs = dispatch(self.store, "/api/sections", {"edition": "gen-jps", "focus": "gen-jps/11:4"})
        self.assertEqual(secs[0]["section"], "Chapter 11")
        self.assertEqual(secs[0]["focused"], 1)

        units = dispatch(self.store, "/api/units", {"edition": "gen-jps", "section": "Chapter 11"})
        self.assertEqual(len(units), 2)

        hits = dispatch(self.store, "/api/search", {"q": "tower"})
        self.assertEqual(len(hits), 2)

    def test_selection_story_and_range(self):
        sel = dispatch(self.store, "/api/selection", {"id": "story:gen-jps:0"})
        self.assertEqual(sel["span"]["title"], "Genesis")
        self.assertEqual(sel["span"]["kind"], "Story · 11:1 – 11:4")
        self.assertEqual(len(sel["units"]), 2)

        rng = dispatch(self.store, "/api/selection", {"id": "gen-jps/11:1", "end": "gen-jps/11:4"})
        self.assertEqual(len(rng["units"]), 2)

    def test_citation_formatting(self):
        self.assertEqual(
            format_ref_span("gylfe_VIII ¶14#1..gylfe_IX ¶2#5"),
            "The Fooling of Gylfe VIII ¶14 – The Fooling of Gylfe IX ¶2",
        )
        self.assertEqual(
            format_ref_span("gylfe_VIII ¶14#1..gylfe_VIII ¶19#2"),
            "The Fooling of Gylfe VIII ¶14 – ¶19",
        )
        self.assertEqual(format_ref("brage_II ¶3#2"), "Brage's Talk II ¶3")
        self.assertEqual(format_ref("poet_wager ¶1"), "Poetic Diction: Wager ¶1")
        self.assertEqual(format_ref_span("11:1#1..11:1#4"), "11:1")

    def test_matches_and_saved_compare_reuse(self):
        matches = dispatch(self.store, "/api/matches", {"id": "gen-jps/11:1", "end": "gen-jps/11:4", "method": "ordered"})
        self.assertTrue(matches)
        self.assertEqual(matches[0]["work"], "Prose Edda")

        first = dispatch(self.store, "/api/compare", {"id": "gen-jps/11:1", "end": "gen-jps/11:4", "other": "prose-edda/1"})
        second = dispatch(self.store, "/api/compare", {"id": "gen-jps/11:1", "end": "gen-jps/11:4", "other": "prose-edda/1"})
        self.assertEqual(first["run"]["run"], 1)
        self.assertEqual(second["run"]["run"], 1)
        self.assertEqual(len(second["history"]), 1)
        self.assertGreater(first["scores"]["pooled"], 0.8)

    def test_discoveries_dossier_and_stories(self):
        disc = dispatch(self.store, "/api/discoveries", {"split": "dev", "q": "hubristic"})
        self.assertEqual(len(disc["items"]), 1)
        self.assertTrue(disc["items"][0]["synopsis"]["display_only"])
        did = disc["items"][0]["id"]

        d = dispatch(self.store, "/api/dossier", {"id": did})
        self.assertEqual(d["left"]["work_key"], "gen-jps")
        self.assertIn("tower", d["comparison"]["shared_concepts"])
        self.assertEqual(d["synopsis"]["headline"], "A hubristic tower triggers the confusion of tongues")

        st = dispatch(self.store, "/api/stories", {"edition": "gen-jps"})
        self.assertEqual(len(st["works"]), 1)
        self.assertEqual(st["works"][0]["stories"][0]["mode"], "narrative")

        arch = dispatch(self.store, "/api/archetypes", {"lens": "moral", "q": "light"})
        self.assertEqual(len(arch["items"]), 1)
        self.assertEqual(arch["items"][0]["id"], "arch:moral:01")

        tmap = dispatch(self.store, "/api/traditions-map", {})
        self.assertEqual(tmap["traditions"], ["Judaism", "Norse"])
        self.assertIn("moral", tmap["lenses"])

    def test_lambda_handler_alb_framing(self):
        resp = lambda_handler({"httpMethod": "GET", "path": "/api/health"}, store=self.store)
        self.assertEqual(resp["statusCode"], 200)
        self.assertEqual(json.loads(resp["body"])["status"], "ok")
        self.assertNotIn("Cache-Control", resp["headers"])

        cat = lambda_handler({"httpMethod": "GET", "path": "/api/catalog"}, store=self.store)
        self.assertEqual(cat["statusCode"], 200)
        self.assertEqual(cat["headers"]["Cache-Control"], "public, max-age=300")

        opt = lambda_handler({"httpMethod": "OPTIONS", "path": "/api/catalog"}, store=self.store)
        self.assertEqual(opt["statusCode"], 204)

        missing = lambda_handler({"httpMethod": "GET", "path": "/api/dossier", "queryStringParameters": {"id": "nope"}}, store=self.store)
        self.assertEqual(missing["statusCode"], 404)

    def test_cold_s3_cache_restore_skips_uc_refresh(self):
        import shutil

        # Copy the fixture DuckDB file into a fresh path via _try_download_s3_cache and ensure
        # _refresh_local_cache is never called.
        src_db = self.store.cache_path
        if self.store._local_con is not None:
            self.store._local_con.close()
            self.store._local_con = None
        restored_path = Path(self._tmp.name) / "cold-restored.duckdb"
        cold_store = ReaderStore(cache_path=restored_path, offline=False)

        def fake_download():
            shutil.copy2(src_db, restored_path)
            return True

        def fail_refresh(_con):
            raise AssertionError("UC refresh should not run when S3 cache is restored")

        cold_store._try_download_s3_cache = fake_download  # type: ignore[method-assign]
        cold_store._refresh_local_cache = fail_refresh  # type: ignore[method-assign]
        try:
            cat = dispatch(cold_store, "/api/catalog", {})
            self.assertEqual(len(cat["editions"]), 2)
        finally:
            if cold_store._local_con is not None:
                cold_store._local_con.close()


if __name__ == "__main__":
    unittest.main()
