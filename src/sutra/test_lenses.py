"""Unit tests for the 3-lens discovery, multi-tradition clustering, and tradition-map module."""

from __future__ import annotations

import unittest

import numpy as np

from sutra.discovery import lenses


def _story(
    sid: str,
    trad: str,
    work: str,
    *,
    agents: list[str] | None = None,
    objs: list[str] | None = None,
    obj_actions: list[tuple[str, int]] | None = None,
    actions: list[tuple[str, str]] | None = None,
    deontic: list[dict] | None = None,
    evaluative: list[dict] | None = None,
    eval_lex: list[tuple[str, int]] | None = None,
    causal: list[dict] | None = None,
    conditional: list[dict] | None = None,
    contrastive: list[dict] | None = None,
    concepts: list[tuple[str, int]] | None = None,
) -> dict:
    return {
        "id": sid,
        "work_key": work,
        "tradition": trad,
        "ref_span": sid,
        "mode": "narrative",
        "preview": f"Story {sid} from {trad}",
        "agents": [{"id": i + 1, "label": a, "lemma": a.lower(), "category": "agent", "count": 3} for i, a in enumerate(agents or [])],
        "places_objects": [{"id": i + 10, "label": o, "lemma": o.lower(), "category": "place_or_object", "count": 3} for i, o in enumerate(objs or [])],
        "concepts": concepts or [],
        "action_seq": [
            {"id": i, "lemma": v, "cls": lenses.ACTION_CLASSES.get(v, v), "pol": pol, "args": [], "links": []}
            for i, (v, pol) in enumerate(actions or [])
        ],
        "normative": {
            "deontic": deontic or [],
            "causal": causal or [],
            "conditional": conditional or [],
            "contrastive": contrastive or [],
            "evaluative": evaluative or [],
            "eval_lexicon": eval_lex or [],
        },
        "object_actions": obj_actions or [],
    }


class TestLenses(unittest.TestCase):
    def test_extract_story_features_separates_roles_and_normative_frames(self) -> None:
        # Synthetic UD sentence: "Zoroaster built a tower because men were proud."
        sent1 = [
            {"id": 1, "text": "Zoroaster", "lemma": "Zoroaster", "upos": "PROPN", "feats": None, "head": 2, "deprel": "nsubj", "start": 0, "end": 9},
            {"id": 2, "text": "built", "lemma": "build", "upos": "VERB", "feats": "Tense=Past", "head": 0, "deprel": "root", "start": 10, "end": 15},
            {"id": 3, "text": "a", "lemma": "a", "upos": "DET", "feats": None, "head": 4, "deprel": "det", "start": 16, "end": 17},
            {"id": 4, "text": "tower", "lemma": "tower", "upos": "NOUN", "feats": None, "head": 2, "deprel": "obj", "start": 18, "end": 23},
            {"id": 5, "text": "because", "lemma": "because", "upos": "SCONJ", "feats": None, "head": 8, "deprel": "mark", "start": 24, "end": 31},
            {"id": 6, "text": "men", "lemma": "man", "upos": "NOUN", "feats": None, "head": 8, "deprel": "nsubj", "start": 32, "end": 35},
            {"id": 7, "text": "were", "lemma": "be", "upos": "AUX", "feats": "Tense=Past", "head": 8, "deprel": "cop", "start": 36, "end": 40},
            {"id": 8, "text": "proud", "lemma": "proud", "upos": "ADJ", "feats": None, "head": 2, "deprel": "advcl", "start": 41, "end": 46},
        ]
        # Repeat sentence so agents/objects hit count >= 2
        feats = lenses.extract_story_features([sent1, sent1], doc_ents=[(0, 9, "PERSON")])
        agent_labels = {a["label"] for a in feats["agents"]}
        obj_lemmas = {o["lemma"] for o in feats["places_objects"]}
        self.assertIn("Zoroaster", agent_labels)
        self.assertIn("tower", obj_lemmas)
        self.assertNotIn("tower", agent_labels)
        self.assertTrue(any(oa.startswith("tower:CREATE_BUILD") for oa, _ in feats["object_actions"]))
        self.assertTrue(any(ev["quality"] == "proud" for ev in feats["normative"]["evaluative"]))
        self.assertTrue(any(c["head_class"] == "CREATE_BUILD" for c in feats["normative"]["causal"]))

    def test_ethical_frames_filters_dialogue_commands_and_matches_true_ethics(self) -> None:
        # Two dialogue stories sharing only "sit down / tell you" must be rejected
        dialogue_cmd = [
            {"kind": "command", "verb": "sit", "action_class": "sit", "objs": ["you"]},
            {"kind": "command", "verb": "tell", "action_class": "SPEAK_DIRECT", "objs": ["me"]},
            {"kind": "forbid", "verb": "let", "action_class": "let", "objs": ["him"]},
        ] * 3
        ethics_a = _story(
            "dham", "Buddhism", "dham",
            deontic=[
                {"kind": "forbid", "verb": "kill", "action_class": "DESTROY_HARM", "objs": ["creature"]},
                {"kind": "command", "verb": "restrain", "action_class": "REFRAIN_CONTROL", "objs": ["anger"]},
            ],
            evaluative=[{"polarity": "positive", "quality": "wise", "subjs": ["man"]}, {"polarity": "positive", "quality": "free", "subjs": ["sage"]}],
            eval_lex=[("wise", 3), ("free", 3), ("righteous", 2)],
            contrastive=[{"head_class": "DESTROY_HARM", "dep_class": "REFRAIN_CONTROL"}],
        )
        ethics_b = _story(
            "dao", "Taoism", "dao",
            deontic=[
                {"kind": "forbid", "verb": "kill", "action_class": "DESTROY_HARM", "objs": ["creature"]},
                {"kind": "command", "verb": "restrain", "action_class": "REFRAIN_CONTROL", "objs": ["anger"]},
            ],
            evaluative=[{"polarity": "positive", "quality": "wise", "subjs": ["sage"]}, {"polarity": "positive", "quality": "free", "subjs": ["sage"]}],
            eval_lex=[("wise", 3), ("free", 2), ("righteous", 2)],
            contrastive=[{"head_class": "DESTROY_HARM", "dep_class": "REFRAIN_CONTROL"}],
        )
        # Need background docs so IDF max_df_share doesn't drop shared features
        filler = [
            _story(f"f{k}", t, f"w{k}", eval_lex=[("wicked", 5)], evaluative=[{"polarity": "negative", "quality": "wicked", "subjs": []}])
            for k, t in enumerate(["Norse", "Greek", "Egyptian", "Mesopotamian", "Mesoamerican", "Zoroastrianism"])
        ]
        stories = [
            _story("dlg1", "Judaism", "g", deontic=dialogue_cmd),
            _story("dlg2", "Mesoamerican", "p", deontic=dialogue_cmd),
            ethics_a,
            ethics_b,
            *filler,
        ]
        hits, all_scores = lenses.score_ethical_frames(stories, max_df_share=0.6)
        self.assertNotIn((0, 1), all_scores)
        self.assertTrue(any({h["i"], h["j"]} == {2, 3} for h in hits))

    def test_ethical_frames_does_not_double_count_rare_command_verbs(self) -> None:
        # Rare unclassed verb 'wipe' + pronoun object 'they' must not double-count into a fake match
        rare_cmd = [
            {"kind": "command", "verb": "wipe", "action_class": "wipe", "objs": ["they", "what"]},
        ] * 5
        a = _story("w1", "Norse", "n", deontic=rare_cmd, eval_lex=[("good", 2), ("true", 1)])
        b = _story("w2", "Buddhism", "b", deontic=rare_cmd, eval_lex=[("good", 2), ("true", 1)])
        filler = [
            _story(f"f{k}", t, f"wk{k}", eval_lex=[("wicked", 5)], evaluative=[{"polarity": "negative", "quality": "wicked", "subjs": []}])
            for k, t in enumerate(["Taoism", "Greek", "Egyptian", "Mesopotamian", "Mesoamerican", "Zoroastrianism"])
        ]
        _, all_scores = lenses.score_ethical_frames([a, b, *filler], max_df_share=0.6)
        self.assertNotIn((0, 1), all_scores)

    def test_concrete_motifs_rejects_single_or_double_object_traps(self) -> None:
        # Bread/house trap has only 2 distinct concrete objects (even with multiple OA features)
        trap_a = _story("mark", "Christianity", "m", objs=["bread", "house"], obj_actions=[("bread:GIVE_TAKE", 3), ("house:DISPERSE_MOVE", 3)])
        trap_b = _story("dead", "Egyptian", "d", objs=["bread", "house"], obj_actions=[("bread:GIVE_TAKE", 3), ("house:DISPERSE_MOVE", 3)])
        # Genuine 4-object World Tree cluster pair
        tree_a = _story("gita", "Hinduism", "g", objs=["tree", "root", "seed", "fruit"], obj_actions=[("tree:EAT_GROW", 2), ("fruit:GIVE_TAKE", 2)])
        tree_b = _story("edda", "Norse", "e", objs=["tree", "root", "seed", "fruit"], obj_actions=[("tree:EAT_GROW", 2), ("fruit:GIVE_TAKE", 2)])
        bg = [
            _story(f"b{k}", t, f"w{k}", objs=[f"altar{k}", f"chariot{k}", f"spear{k}"])
            for k, t in enumerate(["Buddhism", "Taoism", "Jainism", "Zoroastrianism", "Mesoamerican", "Mesopotamian", "Judaism", "Greek", "Shinto", "Confucianism"])
        ]
        hits, filtered = lenses.score_concrete_motifs([trap_a, trap_b, tree_a, tree_b, *bg], min_distinct_objects=3)
        self.assertNotIn((0, 1), filtered)
        self.assertIn((2, 3), filtered)
        self.assertTrue(any({h["i"], h["j"]} == {2, 3} for h in hits))

    def test_action_causal_caps_single_verb_dominance(self) -> None:
        # Pair dominated solely by one rare repeated verb 'dig' + generic speech/move should be capped out
        dig_seq = [("dig", "positive"), ("speak", "positive"), ("dig", "positive"), ("walk", "positive"), ("dig", "positive"), ("dig", "positive")] * 3
        a = _story("a", "Judaism", "w1", actions=dig_seq)
        b = _story("b", "Mesoamerican", "w2", actions=dig_seq)
        # Diverse causal/action sequence across multiple verbs & classes
        rich_seq = [
            ("hear", "positive"), ("delight", "positive"), ("summon", "positive"),
            ("dance", "positive"), ("ask", "positive"), ("swear", "positive"), ("behead", "positive"),
        ] * 2
        rich_causal = [{"dep_class": "PERCEIVE_KNOW", "head_class": "FEEL_DESIRE", "dep_verb": "hear", "head_verb": "delight"}]
        c = _story("c", "Christianity", "w3", actions=rich_seq, causal=rich_causal)
        d = _story("d", "Norse", "w4", actions=rich_seq, causal=rich_causal)
        bg = [
            _story(f"bg{k}", t, f"wb{k}", actions=[("walk", "positive"), ("speak", "positive"), ("eat", "positive"), ("sleep", "positive"), ("build", "positive"), ("sing", "positive")])
            for k, t in enumerate(["Buddhism", "Taoism", "Jainism", "Hinduism", "Egyptian", "Zoroastrianism", "Mesopotamian", "Greek"])
        ]
        # Strict single-verb cap should reject a single-verb-dominated pair while keeping rich multi-action pairs
        hits, scores = lenses.score_action_causal([a, b, c, d, *bg], max_single_verb_share=0.25, min_sw_ratio=1.0)
        self.assertIn((2, 3), scores)
        self.assertTrue(any({h["i"], h["j"]} == {2, 3} for h in hits))

    def test_multitradition_clustering_recovers_clique_and_drops_pairwise_trap(self) -> None:
        stories = [
            _story("s0", "Judaism", "w0", objs=["tree", "root", "seed"], eval_lex=[("good", 2)]),
            _story("s1", "Mesoamerican", "w1", objs=["tree", "root", "seed"], eval_lex=[("good", 2)]),
            _story("s2", "Norse", "w2", objs=["tree", "root", "seed"], eval_lex=[("good", 2)]),
            _story("s3", "Zoroastrianism", "w3", objs=["tree", "root", "seed"], eval_lex=[("good", 2)]),
            # Isolated 2-tradition pairwise trap
            _story("t0", "Christianity", "w4", objs=["bread"]),
            _story("t1", "Egyptian", "w5", objs=["bread"]),
        ]
        scores = {
            # Dense 4-tradition clique
            (0, 1): 0.45, (1, 0): 0.45,
            (0, 2): 0.42, (2, 0): 0.42,
            (0, 3): 0.40, (3, 0): 0.40,
            (1, 2): 0.44, (2, 1): 0.44,
            (1, 3): 0.39, (3, 1): 0.39,
            (2, 3): 0.41, (3, 2): 0.41,
            # High-scoring isolated 2-tradition trap
            (4, 5): 0.50, (5, 4): 0.50,
        }

        nmf = lenses.cluster_archetypes_nmf(stories, scores, k=3, min_edge=0.05, min_loading=0.30, min_traditions=3)
        self.assertEqual(len(nmf["clusters"]), 1)
        self.assertEqual(nmf["clusters"][0]["n_traditions"], 4)
        self.assertNotIn(4, nmf["clusters"][0]["member_indices"])
        self.assertNotIn(5, nmf["clusters"][0]["member_indices"])

        cores = lenses.cluster_graph_cores(stories, scores, k_mutual=4, min_score=0.05, min_other_trads=2, min_traditions=3)
        self.assertEqual(len(cores), 1)
        self.assertEqual(cores[0]["n_traditions"], 4)
        self.assertIn("tree(4T)", cores[0]["signature"]["shared_objects"])

        # Tradition map over two lenses should build cleanly without error
        tmap = lenses.build_tradition_map(
            stories,
            clusters_by_lens={"moral": nmf["clusters"], "motif": cores},
            nmf_loadings_by_lens={"moral": nmf["loadings"]},
            n_groups=2,
        )
        self.assertEqual(len(tmap["traditions"]), 6)
        self.assertIn("moral", tmap["lenses"])
        self.assertEqual(tmap["lenses"]["moral"]["n_components"], 1)

    def test_score_moral_vectors_excludes_abrahamic_internal(self) -> None:
        stories = [
            _story("g1", "Judaism", "gen"),
            _story("g2", "Judaism", "gen"),
            _story("m1", "Christianity", "mark"),
            _story("m2", "Christianity", "mark"),
            _story("p1", "Mesoamerican", "popol"),
            _story("p2", "Mesoamerican", "popol"),
        ]
        # Make g1 identical to m1 AND p1; g1<->m1 must be excluded (Abrahamic-internal) while g1<->p1 is scored
        vecs = np.array([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ], dtype=np.float32)
        _, all_scores = lenses.score_moral_vectors(stories, vecs, min_csls=-1.0)
        self.assertNotIn((0, 2), all_scores)
        self.assertIn((0, 4), all_scores)

    def test_tradition_balanced_nmf_preserves_small_tradition_archetype(self) -> None:
        # 2 giant traditions (15 stories each) with dense pair block vs 3 small traditions (1 story each) forming a 3T clique
        stories = (
            [_story(f"bigA{i}", "Shinto", "sh") for i in range(15)]
            + [_story(f"bigB{i}", "Islam", "is") for i in range(15)]
            + [
                _story("sm0", "Taoism", "dao"),
                _story("sm1", "Buddhism", "dham"),
                _story("sm2", "Hinduism", "gita"),
            ]
        )
        scores: dict[tuple[int, int], float] = {}
        for i in range(15):
            for j in range(15, 30):
                scores[(i, j)] = scores[(j, i)] = 0.35
        for a, b in ((30, 31), (30, 32), (31, 32)):
            scores[(a, b)] = scores[(b, a)] = 0.35

        bal = lenses.cluster_archetypes_nmf(stories, scores, k=2, min_edge=0.05, min_traditions=3, balance_traditions=True)
        self.assertEqual(len(bal["clusters"]), 1)
        self.assertEqual(bal["clusters"][0]["traditions"], ["Buddhism", "Hinduism", "Taoism"])


if __name__ == "__main__":
    unittest.main()
