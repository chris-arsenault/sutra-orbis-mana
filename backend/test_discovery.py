import json
import unittest
from unittest.mock import patch

import numpy as np

from . import compositions, corpus, graph
from .discovery import align, boundaries, calibration, hierarchy, lexical, metrics, ranking, recipe, signals, views
from .discovery.sequence import Sequence
from .pipeline import PARALLEL, Build, lineage
from .recording import Recorder
from .research import selection
from .spans import parts

D = 32


def topics(rng, count):
    centres = rng.normal(size=(count, D))
    return centres / np.linalg.norm(centres, axis=1, keepdims=True)


def unit(rng, centre, noise=0.35):
    v = centre + noise * rng.normal(size=D) / np.sqrt(D)
    return v / np.linalg.norm(v)


def sequence(edition, vectors, texts=None, sections=None):
    n = len(vectors)
    return Sequence(edition, [f"{edition}/{i}" for i in range(n)], np.arange(n),
                    texts or [f"common words here {i}" for i in range(n)], sections or ["s"] * n,
                    np.asarray(vectors), np.ones(n))


def blocks(rng, centres, sizes, edition="e", noise=0.35):
    vectors = [unit(rng, centres[t], noise) for t, size in sizes for _ in range(size)]
    return sequence(edition, vectors)


class SegmentationTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)
        self.centres = topics(self.rng, 3)
        self.seq = blocks(self.rng, self.centres, [(0, 20), (1, 20), (2, 20)])

    def test_multiscale_peaks_and_pelt_recover_planted_boundaries(self):
        params = {**recipe.SEGMENT, "scales": [2, 4, 8]}
        score, components = signals.evidence(self.seq, params)
        self.assertEqual(set(components), {"centroid@2", "centroid@4", "centroid@8"})
        cuts, details = boundaries.peaks(score, params["min_prominence"], params["min_distance"], params["min_size"])
        self.assertEqual(metrics.boundary_scores(cuts, [19, 39], 1)["f1"], 1.0)
        self.assertTrue(all(details[k]["prominence"] >= 1.0 for k in cuts))
        cuts, details = boundaries.pelt(self.seq, 2.0, 2)
        self.assertEqual(cuts, [19, 39])
        self.assertTrue(all(d["dispersion_gain"] > d["penalty"] for d in details.values()))

    def test_every_vector_signal_peaks_at_a_planted_boundary(self):
        for name in ("centroid", "pairwise", "energy", "mmd", "adjacent"):
            with self.subTest(name):
                values = {"centroid": signals.centroid, "pairwise": signals.pairwise, "energy": signals.energy,
                          "mmd": signals.mmd, "adjacent": signals.adjacent}[name](self.seq, 4)
                self.assertIn(int(np.nanargmax(values)), (19, 39))

    def test_gaps_without_enough_context_are_missing_evidence(self):
        values = signals.centroid(self.seq, 8, min_evidence=0.5)
        self.assertTrue(np.isnan(values[:3]).all() and np.isnan(values[-3:]).all())
        self.assertTrue(np.isfinite(values[3:-3]).all())

    def test_section_prior_and_lexical_signals_combine_with_weights(self):
        texts = ["alpha beta gamma"] * 30 + ["delta epsilon zeta"] * 30
        # Identical vectors, so only the lexical and section evidence can place the boundary.
        seq = sequence("t", [self.centres[0]] * 60, texts, ["a"] * 30 + ["b"] * 30)
        params = {**recipe.SEGMENT, "scales": [4], "lexical_weight": 1.0, "persistence_weight": 1.0, "section_weight": 1.0}
        score, components = signals.evidence(seq, params)
        self.assertIn("cohesion@4", components)
        self.assertIn("section", components)
        self.assertEqual(int(np.nanargmax(score)), 29)

    def test_sliding_cohesion_matches_a_direct_computation(self):
        rng = np.random.default_rng(3)
        words = ["ka", "lo", "mi", "nu", "pe", "ra", "su"]
        texts = [" ".join(rng.choice(words, size=rng.integers(1, 6))) for _ in range(25)]
        vocab = lexical.Vocabulary(texts)
        fast = lexical.cohesion(vocab, 3)
        for g in range(1, 25):
            left, right = {}, {}
            for k in range(max(0, g - 3), g):
                for t, c in vocab.counts[k].items():
                    left[t] = left.get(t, 0) + c * vocab.idf[t]
            for k in range(g, min(25, g + 3)):
                for t, c in vocab.counts[k].items():
                    right[t] = right.get(t, 0) + c * vocab.idf[t]
            dot = sum(v * right.get(t, 0) for t, v in left.items())
            norm = np.sqrt(sum(v * v for v in left.values()) * sum(v * v for v in right.values()))
            self.assertAlmostEqual(fast[g - 1], 1 - dot / norm, places=9)

    def test_tokens_keep_combining_marks_inside_words(self):
        self.assertEqual(lexical.tokens("בְּרֵאשִׁית, בָּרָא!"), ["בְּרֵאשִׁית", "בָּרָא"])
        self.assertEqual(lexical.tokens("Saṃyutta-nikāya"), ["saṃyutta", "nikāya"])


class CompositionTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2)
        self.centres = topics(self.rng, 3)

    def test_agglomeration_merges_within_topics_and_stops_between_them(self):
        seq = blocks(self.rng, self.centres, [(0, 20), (1, 20), (2, 20)], noise=0.2)
        segments = [(i, i + 5) for i in range(0, 60, 5)]
        nodes, tops = hierarchy.agglomerate(seq, segments, None, {**recipe.COMPOSE, "stop": 20.0})
        self.assertEqual([(nodes[t].start, nodes[t].stop) for t in tops], [(0, 20), (20, 40), (40, 60)])
        merged = [n for n in nodes if n.children]
        self.assertTrue(all(nodes[c].start >= n.start and nodes[c].stop <= n.stop for n in merged for c in n.children))
        self.assertTrue(all(n.evidence["cost"] <= n.evidence["threshold"] for n in merged))

    def test_division_finds_the_same_blocks_top_down(self):
        seq = blocks(self.rng, self.centres, [(0, 20), (1, 20), (2, 20)], noise=0.2)
        nodes, roots = hierarchy.divide(seq, {**recipe.COMPOSE, "min_gain": 50.0})
        leaves = sorted((n.start, n.stop) for n in nodes if not n.children)
        self.assertEqual(leaves, [(0, 20), (20, 40), (40, 60)])

    def test_resumption_needs_lexical_evidence_beyond_topic(self):
        vectors = [unit(self.rng, self.centres[t]) for t, size in [(0, 8), (1, 8), (0, 8), (2, 8), (0, 8)] for _ in range(size)]
        # The names recur in two units of the first and third segments; the fifth segment shares
        # their topic but not their names, and every other word is common or unique.
        texts = [f"the word{i} came" for i in range(40)]
        for i in (2, 5, 17, 20):
            texts[i] += " Xanthos spoke with Melora"
        seq = sequence("r", vectors, texts)
        segments = [(0, 8), (8, 16), (16, 24), (24, 32), (32, 40)]
        found = hierarchy.resumptions(seq, segments, {**recipe.RESUME, "rare_share": 0.15})
        self.assertEqual([(f["first"], f["second"]) for f in found], [(0, 2)])
        self.assertIn("xanthos", found[0]["shared"])


class AlignmentTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(4)

    def test_smith_waterman_traces_a_shared_passage_with_an_insertion(self):
        shared = [unit(self.rng, c, 0.1) for c in topics(self.rng, 12)]
        noise = lambda k: [unit(self.rng, c, 0.1) for c in topics(self.rng, k)]
        a = np.array(noise(5) + shared + noise(5))
        b = np.array(noise(7) + shared[:6] + noise(3) + shared[6:] + noise(4))
        found = align.smith_waterman(a @ b.T, 0.5, 0.3, 0.1)
        expected = [(5 + i, 7 + i) for i in range(6)] + [(5 + i, 10 + i) for i in range(6, 12)]
        self.assertEqual(found["pairs"], expected)
        self.assertEqual(found["gaps"], [{"side": "right", "start": 13, "length": 3}])

    def test_affine_gaps_prefer_one_long_gap_to_several_short_ones(self):
        s = np.full((4, 7), -1.0)
        s[0, 0] = s[1, 1] = s[2, 5] = s[3, 6] = 2.0
        found = align.smith_waterman(s, 0.0, 1.0, 0.1)
        self.assertEqual(found["pairs"], [(0, 0), (1, 1), (2, 5), (3, 6)])
        self.assertEqual(found["gaps"], [{"side": "right", "start": 2, "length": 3}])

    def test_comparative_discovery_beats_its_nulls_and_finds_nothing_in_unrelated_text(self):
        centres = topics(self.rng, 60)
        shared = [unit(self.rng, c, 0.15) for c in centres[:15]]
        a = sequence("a", [unit(self.rng, c) for c in centres[15:35]] + shared + [unit(self.rng, c) for c in centres[35:45]])
        b = sequence("b", [unit(self.rng, c) for c in centres[45:55]] + shared[:8] + [unit(self.rng, centres[55])]
                     + shared[8:] + [unit(self.rng, c) for c in centres[56:60]])
        params = {**recipe.ALIGN, "background_quantile": 0.95}
        found = recipe.comparative(a, b, recipe.pair_anchors(a, b, 3, "csls"), params)
        best = found[0]
        self.assertTrue(best["discovery"])
        self.assertEqual(best["left"], (20, 35))
        self.assertEqual(best["right"], (10, 26))
        self.assertLess(best["p"], 0.05)
        self.assertEqual(best["gaps"], [{"side": "right", "start": 18, "length": 1}])
        unrelated = sequence("c", [unit(self.rng, c) for c in topics(self.rng, 45)])
        self.assertFalse(any(f["discovery"] for f in recipe.comparative(a, unrelated, recipe.pair_anchors(a, unrelated, 3, "csls"), params)))

    def test_csls_demotes_a_hub(self):
        centres = topics(self.rng, 20)
        a = np.array([unit(self.rng, c, 0.6) for c in centres])
        hub = centres.mean(axis=0)
        b = np.array([unit(self.rng, c, 0.6) for c in centres] + [hub / np.linalg.norm(hub)])
        raw = [j for _, j, _, _, _ in align.anchors(a, b, 1, "cosine")]
        scaled = [j for _, j, _, _, _ in align.anchors(a, b, 1, "csls")]
        self.assertGreaterEqual(raw.count(20), scaled.count(20))
        self.assertGreater(calibration.k_occurrence_skew(raw, len(b)), calibration.k_occurrence_skew(scaled, len(b)) - 1e-9)

    def test_order_free_views_ignore_shuffling_and_sequence_views_do_not(self):
        a = np.array([unit(self.rng, c, 0.1) for c in topics(self.rng, 10)])
        b = a[self.rng.permutation(10)]
        same, shuffled = views.compare(a, a), views.compare(a, b)
        self.assertAlmostEqual(same["coverage"], shuffled["coverage"], places=6)
        self.assertAlmostEqual(same["transport"], shuffled["transport"], places=3)
        self.assertGreater(same["local"] * same["local_left_coverage"], shuffled["local"] * shuffled["local_left_coverage"])
        self.assertGreater(same["ordered"], shuffled["ordered"])


class MetricTests(unittest.TestCase):
    def test_boundary_and_span_measures(self):
        self.assertEqual(metrics.boundary_scores([10, 20], [11, 30], 1)["f1"], 0.5)
        self.assertEqual(metrics.pk([9, 19], [9, 19], 30), 0.0)
        self.assertEqual(metrics.window_diff([9, 19], [9, 19], 30), 0.0)
        self.assertGreater(metrics.window_diff([], [9, 19], 30), 0.0)
        agreement = metrics.span_agreement([(0, 20)], [(0, 10), (10, 20)])
        self.assertEqual(agreement["overmerge"], 1.0)

    def test_retrieval_measures_fusion_and_collapse(self):
        self.assertEqual(metrics.ndcg(["a", "b"], {"a": 2, "b": 1}, 2), 1.0)
        self.assertEqual(metrics.recall_at_k(["a", "x"], ["a", "b"], 2), 0.5)
        fused = ranking.reciprocal_rank_fusion({"v1": ["a", "b"], "v2": ["b", "c"]})
        self.assertEqual(fused[0][0], "b")
        items = [{"key": 1, "pair": ("x", "y"), "left": (0, 10), "right": (0, 10), "score": 5},
                 {"key": 2, "pair": ("x", "y"), "left": (1, 10), "right": (1, 10), "score": 3},
                 {"key": 3, "pair": ("x", "y"), "left": (50, 60), "right": (0, 10), "score": 1}]
        kept, absorbed = ranking.collapse(items, 0.5)
        self.assertEqual([k["key"] for k in kept], [1, 3])
        self.assertEqual(absorbed, {2: 1})
        self.assertEqual(calibration.benjamini_hochberg([0.01, 0.03, 0.5], 0.05), [True, True, False])
        self.assertEqual(calibration.benjamini_hochberg([0.01, 0.04, 0.5], 0.05), [True, False, False])


class StageTests(unittest.TestCase):
    """compose and parallels write through the recorder, materialize, reuse and prune."""

    def setUp(self):
        self.db = corpus.connect(":memory:")
        self.addCleanup(self.db.close)
        rng = np.random.default_rng(5)
        centres = topics(rng, 40)
        shared = [unit(rng, c, 0.15) for c in centres[:12]]
        self.seqs = {
            "a": sequence("a", [unit(rng, c) for c in centres[12:24]] + shared + [unit(rng, c) for c in centres[24:30]]),
            "b": sequence("b", [unit(rng, c) for c in centres[30:36]] + shared + [unit(rng, c) for c in centres[36:40]]),
        }
        for e, seq in self.seqs.items():
            self.db.execute("INSERT INTO editions(id,work,tradition,language,url) VALUES(?,?,?,'en',?)",
                            (e, e, e, f"https://example.invalid/{e}"))
            self.db.executemany("INSERT INTO units(id,edition_id,pos,ref,text,section) VALUES(?,?,?,?,?,?)",
                                [(u, e, i, str(i), t, "s") for i, (u, t) in enumerate(zip(seq.units, seq.texts))])
        run = self.db.execute("INSERT INTO runs(stage,scope,fingerprint,params,inputs,started) VALUES('neighbors','unit','f','{}','{}','t')").lastrowid
        a, b = self.seqs["a"], self.seqs["b"]
        best = a.vectors @ b.vectors.T
        self.anchors = [(a.units[i], b.units[int(best[i].argmax())], float(best[i].max())) for i in range(len(a))]
        self.db.executemany("INSERT INTO edges VALUES(?,?,'semantic neighbor','',?,'m','neighbors','unit',?)",
                            [(x, y, s, run) for x, y, s in self.anchors])
        self.db.commit()
        self.embedded = {"a": "va", "b": "vb"}

    def build(self):
        build = Build(self.db, ["a", "b"], ("compose", "parallels"), log=lambda *_: None)
        with patch.object(Build, "sequence", lambda self_, e: self.seqs[e]):
            for e in ("a", "b"):
                build.compose(e, self.embedded)
            build.parallels(self.embedded)
        return build

    def test_stages_record_compositions_alignments_and_parallel_edges(self):
        build = self.build()
        self.assertEqual({p[0] for p in build.plan}, {"compose", "parallels"})
        compose_run = self.db.execute("SELECT run FROM materializations WHERE stage='compose' AND scope='a'").fetchone()[0]
        origins = {o for (row,) in self.db.execute("SELECT origins FROM compositions WHERE run=?", (compose_run,))
                   for o in json.loads(row)}
        self.assertIn("segment:peaks", origins)
        edge = self.db.execute("SELECT src,dst,evidence FROM edges WHERE kind=?", (PARALLEL,)).fetchone()
        self.assertTrue(edge["src"].startswith("composition/a/") and edge["dst"].startswith("composition/b/"))
        evidence = json.loads(edge["evidence"])
        pairs = self.db.execute("SELECT left_unit,right_unit FROM alignment_pairs WHERE run=? AND alignment=?",
                                (evidence["run"], evidence["alignment"])).fetchall()
        self.assertGreaterEqual(len(pairs), 10)
        self.assertTrue(all(int(l.split("/")[1]) - 12 == int(r.split("/")[1]) - 6 for l, r in pairs))

    def test_unchanged_inputs_rerun_nothing_and_lost_anchors_prune_the_pair(self):
        self.build()
        counts = self.db.execute("SELECT count(*) FROM compositions").fetchone()[0]
        self.assertEqual(self.build().plan, [])
        self.assertEqual(self.db.execute("SELECT count(*) FROM compositions").fetchone()[0], counts)
        self.db.execute("DELETE FROM edges WHERE stage='neighbors'")
        self.db.commit()
        build = self.build()
        self.assertEqual(build.plan, [("prune", "parallels a~b", "the pair no longer has enough anchors")])
        self.assertEqual(self.db.execute("SELECT count(*) FROM alignments").fetchone()[0], 0)
        self.assertEqual(self.db.execute("SELECT count(*) FROM edges WHERE kind=?", (PARALLEL,)).fetchone()[0], 0)

    def test_recorded_intrinsic_output_is_strictly_nested(self):
        self.build()
        run = self.db.execute("SELECT run FROM materializations WHERE stage='compose' AND scope='b'").fetchone()[0]
        spans = {cid: (first, last) for cid, first, last in
                 self.db.execute("SELECT id,first,last FROM compositions WHERE run=?", (run,))}
        for parent, child in self.db.execute("SELECT parent,child FROM containment WHERE run=?", (run,)):
            self.assertTrue(spans[parent][0] <= spans[child][0] and spans[child][1] <= spans[parent][1])
            self.assertNotEqual(spans[parent], spans[child])

    def test_served_compositions_reach_selection_graph_and_lineage(self):
        self.build()
        edge = self.db.execute("SELECT src,dst,evidence FROM edges WHERE kind=?", (PARALLEL,)).fetchone()
        left = compositions.describe(self.db, edge["src"])
        self.assertEqual(left["stage"]["stage"], "parallels")
        self.assertEqual(left["parallels"][0]["other"], edge["dst"])
        self.assertTrue(left["parallels"][0]["discovery"])
        detail = compositions.alignment(self.db, left["parallels"][0]["run"], left["parallels"][0]["alignment"])
        self.assertEqual((detail["left"], detail["right"]), (edge["src"], edge["dst"]))
        self.assertEqual(detail["pairs"][0]["left_text"], self.seqs["a"].texts[int(detail["pairs"][0]["left_id"].split("/")[1])])
        units = parts(self.db, edge["src"])
        self.assertEqual(len(units), left["size"])
        within = compositions.containing(self.db, units[0]["id"])
        self.assertIn(edge["src"], [c["key"] for c in within])
        self.assertTrue(any(o.startswith("segment:") for c in within for o in c["origins"]))
        labels = [e["label"] for e in graph.neighborhood(self.db, edge["src"])["edges"]]
        self.assertTrue(labels[0].startswith("b "))
        self.assertEqual(selection(self.db, edge["src"])["composition"]["key"], edge["src"])
        self.assertIn("parallels", [r["stage"] for r in lineage(self.db, edge["src"])["runs"]])

    def test_recorder_keys_are_stable_across_runs(self):
        runs = [self.db.execute("INSERT INTO runs(stage,scope,fingerprint,params,inputs,started) "
                                "VALUES('x','x','x','{}','{}','t')").lastrowid for _ in range(2)]
        first, second = Recorder(self.db, runs[0]), Recorder(self.db, runs[1])
        units = self.seqs["a"].units[:3]
        self.assertEqual(first.key(first.composition("a", units, "x")), second.key(second.composition("a", units, "y")))


if __name__ == "__main__":
    unittest.main()
