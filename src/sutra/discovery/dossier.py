"""End-to-end 5-step comparative discovery & selective dossier pipeline.

Combines the empirically validated R1 components into one pure-function library:
  1. Clean & granularity-normalize raw units (analysis_units.normalize_edition)
  2. Extract standalone stories & interrupted-story links per book using multiscale peaks +
     lexical/rare-token continuity over per-edition-centered vectors (recipe.intrinsic)
  3. Profile each extracted story's discourse mode to exclude catalogues/genealogies
  4. Discover cross-tradition parallels via two complementary tracks:
       - Track A: ordered local sequence alignment (Smith-Waterman + shuffled-order null)
       - Track B: story-to-story calibrated CSLS matching across non-catalogue stories
  5. Run Stanza + actors.compare_structured selectively on discovered candidate pairs to produce
     interpretable actor/action/concept/mechanism/contrast dossiers.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

import numpy as np

from .. import analysis_units, entities
from ..embedder import sha256
from . import actors, discourse, recipe, sequence
from .align import smith_waterman

ABRAHAMIC = frozenset({"Judaism", "Christianity", "Islam"})

# Validated blind story-extraction defaults from R1 (peaks + lexical/persistence continuity).
STORY_SEGMENT = {
    **recipe.SEGMENT,
    "scales": [4, 8, 16, 32],
    "min_prominence": 1.3,
    "min_distance": 5,
    "min_size": 4,
    "lexical_weight": 0.4,
    "persistence_weight": 0.4,
}
STORY_COMPOSE = {**recipe.COMPOSE, "continuity_weight": 0.3}


def normalize_rows(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def center_rows(x: np.ndarray) -> np.ndarray:
    if len(x) <= 1:
        return normalize_rows(x)
    return normalize_rows(x - x.mean(axis=0, keepdims=True))


def csls_matrix(a: np.ndarray, b: np.ndarray, k: int = 10) -> np.ndarray:
    sim = a @ b.T
    ka, kb = min(k, sim.shape[1]), min(k, sim.shape[0])
    ra = np.partition(sim, -ka, axis=1)[:, -ka:].mean(axis=1, keepdims=True)
    rb = np.partition(sim, -kb, axis=0)[-kb:, :].mean(axis=0, keepdims=True)
    return 2.0 * sim - ra - rb


def prepare_stream(
    work_key: str,
    tradition: str,
    edition_raw_pairs: list[tuple[str, list[dict[str, Any]]]],
    vec_by_uid: dict[str, np.ndarray],
    split_vecs: dict[str, np.ndarray] | None = None,
    *,
    segment_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build one clean, centered, story-segmented work stream from one or more raw editions.

    `edition_raw_pairs` is a list of `(edition_id, raw_units)` (one pair for a single-edition work,
    or multiple ordered tablets such as Enuma Elish I-VII or Gilgamesh I-XII).
    """
    split_vecs = split_vecs or {}
    units: list[dict[str, Any]] = []
    raw_vecs: list[np.ndarray] = []
    quarantined = 0
    multi = len(edition_raw_pairs) > 1

    for ed_id, raw_units in edition_raw_pairs:
        au, quar, _ = analysis_units.normalize_edition(ed_id, raw_units)
        quarantined += len(quar)
        prefix = f"{ed_id.split('-')[2]}:" if (multi and ed_id.startswith("ebl-") and len(ed_id.split("-")) >= 3) else (f"{ed_id}:" if multi else "")
        for u in au:
            if "#" in u["ref_span"]:
                h = sha256(u["text"])
                if h in split_vecs:
                    v = split_vecs[h]
                else:
                    vs = [vec_by_uid[sid] for sid in u["source_unit_ids"] if sid in vec_by_uid]
                    if not vs:
                        continue
                    v = np.mean(vs, axis=0)
            else:
                vs = [vec_by_uid[sid] for sid in u["source_unit_ids"] if sid in vec_by_uid]
                if not vs:
                    continue
                v = np.mean(vs, axis=0)
            v = np.asarray(v, dtype=np.float32)
            v = v / max(float(np.linalg.norm(v)), 1e-12)
            u_copy = {**u, "edition_id": work_key, "pos": len(units), "ref_span": prefix + u["ref_span"]}
            u_copy["id"] = f"{work_key}::a{len(units) + 1}"
            units.append(u_copy)
            raw_vecs.append(v)

    if not units:
        return {"work_key": work_key, "tradition": tradition, "units": [], "vecs": np.zeros((0, 0)), "stories": [], "resumptions": [], "quarantined": quarantined}

    raw_m = normalize_rows(np.stack(raw_vecs))
    vecs = center_rows(raw_m)
    vec_map = {u["id"]: vecs[i] for i, u in enumerate(units)}
    blind_units = [{**u, "section": ""} for u in units]
    seq = sequence.build(work_key, blind_units, vec_map)

    seg_p = dict(segment_params or STORY_SEGMENT)
    # Short works (< 120 units) use finer scales so episodes inside a short tablet/hymn separate cleanly
    if len(units) < 120:
        seg_p = {**seg_p, "scales": [2, 4, 8, 16], "min_prominence": 1.0, "min_distance": 3, "min_size": 3}

    intrinsic = recipe.intrinsic(seq, segment=seg_p, compose=STORY_COMPOSE, resume=recipe.RESUME)

    # Profile each extracted story segment (and flag catalogues)
    stories: list[dict[str, Any]] = []
    cat_unit_idxs: set[int] = set()
    for s_idx, (a, b) in enumerate(intrinsic.segments):
        seg_units = units[a:b]
        # Profile in 5-unit slices if long, else as one span; mark catalogue if majority of slices are catalogue
        if len(seg_units) > 8:
            sub = discourse.profile_spans(seg_units, window=5, stride=3)
            cat_share = sum(1 for x in sub if x["mode"] == "catalogue") / max(len(sub), 1)
            mode = "catalogue" if cat_share >= 0.5 else Counter(x["mode"] for x in sub).most_common(1)[0][0]
            # Track individual catalogue sub-slices for Track A masking
            for sub_i, x in enumerate(sub):
                if x["mode"] == "catalogue":
                    lo = a + sub_i * 3
                    cat_unit_idxs.update(range(lo, min(b, lo + 5)))
        else:
            sp = discourse.profile_spans(seg_units, window=len(seg_units), stride=max(1, len(seg_units)))[0]
            mode = sp["mode"]
            if mode == "catalogue":
                cat_unit_idxs.update(range(a, b))

        sv = vecs[a:b].mean(axis=0)
        sv = sv / max(float(np.linalg.norm(sv)), 1e-12)
        stories.append({
            "story_idx": s_idx,
            "work_key": work_key,
            "tradition": tradition,
            "start": a,
            "stop": b,
            "ref_span": f"{seg_units[0]['ref_span']}..{seg_units[-1]['ref_span']}" if len(seg_units) > 1 else seg_units[0]["ref_span"],
            "mode": mode,
            "units": seg_units,
            "vec": sv,
            "preview": " ".join(u["text"] for u in seg_units[:3])[:160],
        })

    return {
        "work_key": work_key,
        "tradition": tradition,
        "units": units,
        "vecs": vecs,
        "stories": stories,
        "catalogue_unit_indices": cat_unit_idxs,
        "hierarchy_tops": intrinsic.tops,
        "hierarchy_nodes": intrinsic.nodes,
        "resumptions": intrinsic.resumptions,
        "quarantined": quarantined,
    }


def _same_lineage(t1: str, t2: str, exclude_abrahamic_internal: bool) -> bool:
    if t1 == t2:
        return True
    return exclude_abrahamic_internal and t1 in ABRAHAMIC and t2 in ABRAHAMIC


def discover_narrative_alignments(
    streams: dict[str, dict[str, Any]],
    *,
    exclude_abrahamic_internal: bool = True,
    min_pairs: int = 4,
    shuffles: int = 15,
    min_ratio: float = 1.75,
    min_mean_pair_score: float = 0.08,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Track A: Unprompted all-pairs ordered local alignment over non-catalogue units."""
    keys = [
        k for k, s in streams.items()
        if len(s["units"]) >= 15
        and sum(1 for st in s["stories"] if st["mode"] in ("narrative", "dialogue_narrative", "exposition")) / max(len(s["stories"]), 1) >= 0.30
    ]
    filtered: dict[str, tuple[list[dict[str, Any]], np.ndarray]] = {}
    for k in keys:
        s = streams[k]
        keep = [i for i in range(len(s["units"])) if i not in s["catalogue_unit_indices"]]
        if len(keep) >= 10:
            filtered[k] = ([s["units"][i] for i in keep], center_rows(s["vecs"][keep]))

    active_keys = [k for k in keys if k in filtered]
    rng = np.random.default_rng(seed)
    hits: list[dict[str, Any]] = []

    for idx_i, ka in enumerate(active_keys):
        for kb in active_keys[idx_i + 1 :]:
            ta, tb = streams[ka]["tradition"], streams[kb]["tradition"]
            if _same_lineage(ta, tb, exclude_abrahamic_internal):
                continue
            ua, va = filtered[ka]
            ub, vb = filtered[kb]
            mat = csls_matrix(va, vb, k=10)
            bg = float(np.quantile(mat, 0.95))
            res = smith_waterman(mat, bg, 0.15, 0.05)
            if not res or len(res["pairs"]) < min_pairs:
                continue
            score, pairs = res["score"], res["pairs"]
            nulls = []
            for _ in range(shuffles):
                perm = rng.permutation(mat.shape[1])
                nr = smith_waterman(mat[:, perm], bg, 0.15, 0.05)
                nulls.append(nr["score"] if nr else 0.0)
            n_mean = float(np.mean(nulls))
            n_max = float(np.max(nulls))
            ratio = score / max(n_mean, 1e-6)
            mean_pair = float(np.mean([mat[a_i, b_i] for a_i, b_i in pairs]))
            if score > n_max and ratio >= min_ratio and mean_pair >= min_mean_pair_score:
                i0, i1 = pairs[0][0], pairs[-1][0]
                j0, j1 = pairs[0][1], pairs[-1][1]
                hits.append({
                    "track": "A_ordered_narrative",
                    "left_key": ka,
                    "right_key": kb,
                    "left_trad": ta,
                    "right_trad": tb,
                    "score": round(score, 3),
                    "null_mean": round(n_mean, 3),
                    "null_max": round(n_max, 3),
                    "ratio": round(ratio, 2),
                    "n_pairs": len(pairs),
                    "left_units": ua[i0 : i1 + 1],
                    "right_units": ub[j0 : j1 + 1],
                    "left_span": f"{ua[i0]['ref_span']}..{ua[i1]['ref_span']}",
                    "right_span": f"{ub[j0]['ref_span']}..{ub[j1]['ref_span']}",
                    "top_aligned": [
                        (round(float(mat[a_i, b_i]), 3), ua[a_i]["ref_span"], ua[a_i]["text"][:85], ub[b_i]["ref_span"], ub[b_i]["text"][:85])
                        for a_i, b_i in sorted(sorted(pairs, key=lambda p: mat[p[0], p[1]], reverse=True)[:4])
                    ],
                })
    hits.sort(key=lambda h: h["ratio"], reverse=True)
    return hits


def discover_story_matches(
    streams: dict[str, dict[str, Any]],
    *,
    exclude_abrahamic_internal: bool = True,
    max_per_tradition_pair: int = 1,
    limit: int = 12,
) -> list[dict[str, Any]]:
    """Track B: Story-to-story calibrated CSLS matching over extracted non-catalogue stories."""
    pool: list[dict[str, Any]] = []
    for s in streams.values():
        for st in s["stories"]:
            if st["mode"] == "catalogue" or len(st["units"]) < 3:
                continue
            pool.append(st)
    if len(pool) < 4:
        return []

    by_k: dict[str, list[int]] = defaultdict(list)
    for idx, st in enumerate(pool):
        by_k[st["work_key"]].append(idx)
    vecs = np.stack([st["vec"] for st in pool])
    centered = np.empty_like(vecs)
    for idxs in by_k.values():
        centered[idxs] = center_rows(vecs[idxs])

    sim = centered @ centered.T
    bad = np.zeros_like(sim, dtype=bool)
    for i, si in enumerate(pool):
        for j, sj in enumerate(pool):
            if _same_lineage(si["tradition"], sj["tradition"], exclude_abrahamic_internal):
                bad[i, j] = True
    sim_m = np.where(bad, -1e9, sim)
    k_eff = min(10, max(1, int(np.min(np.sum(~bad, axis=1)))))
    rk = np.partition(sim_m, -k_eff, axis=1)[:, -k_eff:].mean(axis=1)
    csls = 2.0 * sim - rk[:, None] - rk[None, :]
    csls[bad] = -1e9

    top_j = np.argmax(csls, axis=1)
    top_s = csls[np.arange(len(pool)), top_j]
    order = np.argsort(top_s)[::-1]

    hits: list[dict[str, Any]] = []
    seen_tp: Counter[tuple[str, str]] = Counter()
    seen_pair: set[tuple[int, int]] = set()
    for i in order:
        j = int(top_j[i])
        if (i, j) in seen_pair or (j, i) in seen_pair or top_s[i] <= -1e8:
            continue
        si, sj = pool[i], pool[j]
        tp = tuple(sorted((si["tradition"], sj["tradition"])))
        if seen_tp[tp] >= max_per_tradition_pair:
            continue
        seen_tp[tp] += 1
        seen_pair.add((i, j))
        hits.append({
            "track": "B_story_match",
            "left_key": si["work_key"],
            "right_key": sj["work_key"],
            "left_trad": si["tradition"],
            "right_trad": sj["tradition"],
            "left_mode": si["mode"],
            "right_mode": sj["mode"],
            "score": round(float(top_s[i]), 3),
            "left_span": si["ref_span"],
            "right_span": sj["ref_span"],
            "left_units": si["units"],
            "right_units": sj["units"],
        })
        if len(hits) >= limit:
            break
    return hits


class RecordingStanza(entities.Stanza):
    """Stanza annotator wrapper that also retains parsed sentences for appositions & concepts."""

    def __init__(self, model_dir=None):
        super().__init__(model_dir=model_dir)
        self.last_sentences: list[list[dict[str, Any]]] = []

    def annotate(self, texts):
        out = super().annotate(texts)
        self.last_sentences = [s for block in out for s in block["sentences"]]
        return out


def build_dossier(hit: dict[str, Any], annotator: Any, *, max_units_per_side: int = 16) -> dict[str, Any]:
    """Selective Stage 2B: parse only the two matched spans and return a structured comparison dossier."""
    def _parse(ed_key: str, span_units: list[dict[str, Any]]):
        capped = span_units[:max_units_per_side]
        ch, mn, ev, _ = entities.read(capped, annotator, max_chars=5000)
        sents = getattr(annotator, "last_sentences", [])
        return capped, {
            "edition_id": ed_key,
            "chains": ch,
            "mentions": mn,
            "events": ev,
            "appositions": actors.extract_appositions(sents),
            "concepts": actors.extract_concepts(sents),
        }

    lu, pl = _parse(hit["left_key"], hit["left_units"])
    ru, pr = _parse(hit["right_key"], hit["right_units"])
    sl = actors.span_signature(f"{hit['left_key']} [{hit['left_span']}]", lu, pl)
    sr = actors.span_signature(f"{hit['right_key']} [{hit['right_span']}]", ru, pr)
    cmp = actors.compare_structured(sl, sr)
    return {**hit, "comparison": cmp, "left_parsed_words": sum(u["words"] for u in lu), "right_parsed_words": sum(u["words"] for u in ru)}
