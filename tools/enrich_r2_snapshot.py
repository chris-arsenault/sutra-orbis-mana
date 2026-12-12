"""Build the unified R2 3-lens + multi-tradition archetype discovery snapshot for the web reader.

Reads the existing story-segmented `works` (27 canonical English work streams, 16 independent
traditions) plus cached Stanza UD+NER parses and `M8` Moral-Instruction embeddings, runs the
validated `sutra.discovery.lenses` pipeline (zero OpenRouter calls, zero Databricks compute),
and writes `.local/discoveries.json` and `api/data/discoveries.json.gz`.

Note on display annotations:
  All clusters, edges, scores, signatures, and tradition maps are 100% algorithmic and zero-LLM.
  Optional `display_title` strings and `synopsis` objects (loaded from `api/data/match_synopses.json`)
  are strictly post-processing UI aids keyed by stable computed IDs and are never read by any
  analytical function.
"""

from __future__ import annotations

import argparse
import gzip
import json
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import numpy as np

from sutra import analysis_units, embedder
from sutra.discovery import lenses

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCRATCH = Path("/home/sulion/.gemini/antigravity-cli/brain/52a4c380-1a29-49b7-82ae-720ce93878ce/scratch")

# Optional display-only titles keyed by frozenset of anchor story work_key:ref prefixes.
# Strictly post-processing presentation labels; never used in any analytical computation.
DISPLAY_TITLES: list[tuple[str, tuple[str, ...], str]] = [
    # Moral NMF archetypes (tradition-balanced k=28)
    ("moral", ("gita-arnold[2", "zhuangzi[CHAPTER XVIII", "dn16-en[dn16:6.8"), "Grief, Mortality & Equanimity Before Death"),
    ("moral", ("gen-jps[1:1", "popol[p. 48", "poetic-edda[lg1.1.1"), "Primordial Creation, Light & Speech"),
    ("moral", ("gita-arnold[4", "analects-legge[XIV", "dao[65"), "The Wise Sage & Detached Virtue"),
    ("moral", ("gilgamesh[II:217", "prose-edda[gylfe_IX", "jps-exodus[19:1"), "Confronting the Awesome Threshold"),
    ("moral", ("gilgamesh[VIII:229", "gita-arnold[9", "dead[165"), "Theophany, Cosmic Majesty & Quest"),
    ("moral", ("john-mandaean[p. 53", "q-pick[3:33", "matt[1:16"), "Miraculous Birth & Chosen Lineage"),
    ("moral", ("gita-arnold[18 ¶23", "mark[11:22", "gen-jps[28:11"), "Faith, Vow & Surrender of the Heart"),
    ("moral", ("gita-arnold[1 ¶1", "dn16-en[dn16:0.1", "poetic-edda[ch2.19"), "Confronting Impending Conflict & Fate"),
    ("moral", ("gita-arnold[18 ¶1", "matt[25:14", "zhuangzi[CHAPTER XXXI"), "Stewardship, Duty & Accountability"),
    ("moral", ("hymn-2[295", "gilgamesh[VI:80", "dead[173"), "Divine Wrath, Devotion & Propitiation"),
    ("moral", ("tlg001-hesiod-en[615", "ebl-1-I-en[122", "jps-exodus[5:1"), "Rebellion Against Oppressive Rule"),
    # Explicit Ethics 2-cores
    ("ethics", ("mark[14:53", "analects-legge[XVII", "zhuangzi[CHAPTER VII"), "Guilt, Integrity & Trial of Character"),
    ("ethics", ("dn16-en[dn16:2.1", "yasna[35.1", "q-pick[5:87"), "Mindfulness, Lawful Restraint & Order"),
    # Concrete Motif 2-cores
    ("motif", ("poetic-edda[lg1.3.20", "popol[p. 76", "bundahishn[25.1"), "Cosmic Sun, Moon, Gold & Silver"),
    ("motif", ("gilgamesh[XI:244", "matt[8:1", "prose-edda[gylfe_XIV"), "Sea Voyage, Boat & Storm Crossing"),
    ("motif", ("gita-arnold[12", "mark[4:1", "bundahishn[27.1"), "Sacred Tree, Root, Seed & Fruit"),
    ("motif", ("zhuangzi[CHAPTER IV", "nihongi1[Volume I p. 43", "prose-edda[gylfe_XII"), "Sacred Tree, Branch & Threshold Door"),
    ("motif", ("jps-exodus[33:12", "tlg001-hesiod-en[450", "prose-edda[brage_IV"), "Sacred Stone, Rock & Divine Trust"),
    ("motif", ("zhuangzi[CHAPTER XII", "uttara-jacobi[Uttar", "bundahishn[18.1"), "Primordial Ocean, Waters & Renewal"),
]


def _pick_display_title(lens_name: str, lead_members: list[dict[str, Any]], signature: dict[str, list[str]]) -> tuple[str, bool]:
    """Match an optional post-processing display label, or fall back to computed signature tokens."""
    keys = [f"{m['work_key']}[{m['ref_span']}" for m in lead_members]
    for target_lens, prefixes, title in DISPLAY_TITLES:
        if target_lens != lens_name:
            continue
        matched = sum(1 for p in prefixes if any(k.startswith(p) for k in keys))
        if matched >= 2:
            return title, True
    # Pure algorithmic fallback from computed signature tokens
    tokens = []
    for bucket in ("shared_concepts", "shared_objects", "shared_moral", "shared_actions"):
        for item in signature.get(bucket, [])[:2]:
            clean = item.split("(", 1)[0].split(":")[-1].replace("_", " ").lower()
            if clean and clean not in tokens:
                tokens.append(clean)
        if len(tokens) >= 3:
            break
    label = " · ".join(t.title() for t in tokens[:3]) if tokens else f"{lens_name.title()} Multi-Tradition Cluster"
    return label, False


def _normalize_dev11_causal(stories: list[dict[str, Any]]) -> None:
    for s in stories:
        norm = s["normative"]
        for key in ("causal", "conditional"):
            fixed = []
            for p in norm.get(key, []):
                if p.get("dep_class") == "UNIVERSAL_AGENT":
                    fixed.append(p)
                else:
                    fixed.append({
                        **p,
                        "head_verb": p["dep_verb"],
                        "head_class": p["dep_class"],
                        "head_pol": p["dep_pol"],
                        "dep_verb": p["head_verb"],
                        "dep_class": p["head_class"],
                        "dep_pol": p["head_pol"],
                    })
            norm[key] = fixed


def _load_npz_vecs(path: Path, model_key: str) -> dict[str, np.ndarray]:
    if not path.is_file():
        return {}
    z = np.load(path, allow_pickle=True)
    meta = json.loads(str(z["meta"]))
    shas = meta.get("keys", {}).get(model_key, [])
    if not shas:
        return {}
    arr = z[f"vecs_{model_key}"]
    return {h: arr[i] for i, h in enumerate(shas)}


def _story_actor_profiles(story: dict[str, Any], *, category: str) -> list[dict[str, Any]]:
    """Build clean actor or place/object summary rows directly from cached UD parses."""
    items = story["agents"] if category == "agent" else story["places_objects"]
    by_cid = {m["id"]: m for m in items}
    does: dict[int, Counter[str]] = {cid: Counter() for cid in by_cid}
    undergoes: dict[int, Counter[str]] = {cid: Counter() for cid in by_cid}
    for e in story.get("action_seq", []):
        v = e["lemma"]
        for a in e.get("args", []):
            cid = a.get("chain")
            if cid not in by_cid:
                continue
            if a["role"] == "subj":
                does[cid][v] += 1
            elif a["role"] in ("obj", "iobj"):
                undergoes[cid][v] += 1

    out = []
    for m in items[:8]:
        cid = m["id"]
        out.append({
            "label": m["label"],
            "mentions": int(m["count"]),
            "epithets": [],
            "does": [v for v, _ in does[cid].most_common(6)],
            "undergoes": [v for v, _ in undergoes[cid].most_common(5)],
            "states": [],
        })
    return out


def _compare_cached_stories(sa: dict[str, Any], sb: dict[str, Any]) -> dict[str, Any]:
    """Compute a clean structured comparison from two cached story UD feature dicts (0s, no coref)."""
    ca = {c: n for c, n in sa.get("concepts", [])}
    cb = {c: n for c, n in sb.get("concepts", [])}
    shared_c = sorted(ca.keys() & cb.keys(), key=lambda k: -(ca[k] + cb[k]))[:12]
    left_only_c = [c for c, _ in sa.get("concepts", []) if c not in cb][:10]
    right_only_c = [c for c, _ in sb.get("concepts", []) if c not in ca][:10]

    va = Counter(e["lemma"] for e in sa.get("action_seq", []) if e["lemma"] not in lenses.TRIVIAL_VERBS)
    vb = Counter(e["lemma"] for e in sb.get("action_seq", []) if e["lemma"] not in lenses.TRIVIAL_VERBS)
    shared_v = sorted(va.keys() & vb.keys(), key=lambda k: -(va[k] + vb[k]))[:10]
    left_only_v = [v for v, _ in va.most_common(16) if v not in vb][:10]
    right_only_v = [v for v, _ in vb.most_common(16) if v not in va][:10]

    ma = Counter(dict(sa.get("normative", {}).get("eval_lexicon", [])))
    mb = Counter(dict(sb.get("normative", {}).get("eval_lexicon", [])))
    shared_m = sorted(ma.keys() & mb.keys(), key=lambda k: -(ma[k] + mb[k]))[:8]
    left_m = [q for q, _ in ma.most_common(10) if q not in mb][:6]
    right_m = [q for q, _ in mb.most_common(10) if q not in ma][:6]

    return {
        "discourse_modes": [sa["mode"], sb["mode"]],
        "shared_concepts": shared_c,
        "left_only_concepts": left_only_c,
        "right_only_concepts": right_only_c,
        "shared_action_verbs": shared_v,
        "left_only_verbs": left_only_v,
        "right_only_verbs": right_only_v,
        "shared_states": shared_m,
        "left_states": left_m,
        "right_states": right_m,
        "left_actors": _story_actor_profiles(sa, category="agent"),
        "right_actors": _story_actor_profiles(sb, category="agent"),
        "left_places_objects": _story_actor_profiles(sa, category="place_or_object"),
        "right_places_objects": _story_actor_profiles(sb, category="place_or_object"),
        "left_mechanisms": [oa for oa, _ in sa.get("object_actions", [])[:6]],
        "right_mechanisms": [oa for oa, _ in sb.get("object_actions", [])[:6]],
    }


def _story_units_slice(
    story_meta: dict[str, Any],
    ordered_ids: list[str],
    idx_of: dict[str, int],
    unit_rows_by_id: dict[str, dict[str, Any]],
    *,
    max_units: int = 24,
) -> list[dict[str, Any]]:
    s0 = idx_of.get(story_meta["start_unit_id"])
    s1 = idx_of.get(story_meta["end_unit_id"])
    if s0 is None or s1 is None:
        return []
    lo, hi = min(s0, s1), max(s0, s1)
    out = []
    for uid in ordered_ids[lo : hi + 1][:max_units]:
        u = unit_rows_by_id[uid]
        txt = analysis_units.clean_text(u["text"])
        if not txt.strip():
            continue
        out.append({
            "id": uid,
            "ref": u["ref"],
            "text": txt,
            "words": len(txt.split()),
            "source_unit_id": uid,
            "source_unit_ids": [uid],
        })
    return out


def _load_synopses(path: Path) -> tuple[dict[str, dict[str, Any]], dict[tuple[str, str, str], dict[str, Any]]]:
    """Load display-only match synopses keyed by dossier ID and (sublens, left_story_id, right_story_id)."""
    if not path.is_file():
        return {}, {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    entries = raw.get("dossiers", raw) if isinstance(raw, dict) else {}
    by_id: dict[str, dict[str, Any]] = {}
    by_pair: dict[tuple[str, str, str], dict[str, Any]] = {}
    for did, item in entries.items():
        if not isinstance(item, dict) or not item.get("headline"):
            continue
        clean = {
            "headline": str(item["headline"]).strip(),
            "summary": str(item.get("summary", "")).strip(),
            "why_matched": str(item.get("why_matched", "")).strip(),
            "key_difference": str(item.get("key_difference", "")).strip(),
            "display_only": True,
            "generated_by": str(item.get("generated_by", "curated-display")).strip(),
        }
        by_id[did] = clean
        sublens = str(item.get("sublens", "")).strip()
        lsid = str(item.get("left_story_id", "")).strip()
        rsid = str(item.get("right_story_id", "")).strip()
        if sublens and lsid and rsid:
            by_pair[(sublens, lsid, rsid)] = clean
            by_pair[(sublens, rsid, lsid)] = clean
    return by_id, by_pair


def _attach_synopses(dossiers: list[dict[str, Any]], synopses_path: Path) -> int:
    by_id, by_pair = _load_synopses(synopses_path)
    attached = 0
    for d in dossiers:
        syn = by_id.get(d["id"])
        if syn is None:
            sublens = str(d.get("sublens") or d.get("track") or "")
            lsid = str((d.get("left") or {}).get("story_id") or "")
            rsid = str((d.get("right") or {}).get("story_id") or "")
            syn = by_pair.get((sublens, lsid, rsid))
        d["synopsis"] = syn
        if syn is not None:
            attached += 1
    return attached


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, default=DEFAULT_SCRATCH)
    parser.add_argument("--base-snapshot", type=Path, default=ROOT / ".local/discoveries.json")
    parser.add_argument("--db", type=Path, default=ROOT / ".local/reader-cache.duckdb")
    parser.add_argument("--synopses", type=Path, default=ROOT / "api/data/match_synopses.json")
    parser.add_argument("--synopses-only", action="store_true", help="Attach synopses to existing snapshot without recomputing clusters/scores")
    parser.add_argument("--out", type=Path, default=ROOT / ".local/discoveries.json")
    parser.add_argument("--out-gz", type=Path, default=ROOT / "api/data/discoveries.json.gz")
    args = parser.parse_args()

    t0 = time.monotonic()
    if args.synopses_only:
        with gzip.open(args.out_gz, "rt", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        n_syn = _attach_synopses(snapshot.get("dossiers", []), args.synopses)
        snapshot.setdefault("counts", {})["synopses"] = n_syn
        raw_bytes = json.dumps(snapshot, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_bytes(raw_bytes)
        with gzip.open(args.out_gz, "wb", compresslevel=9) as gz:
            gz.write(raw_bytes)
        print(
            f"Merged {n_syn}/{len(snapshot.get('dossiers', []))} display-only synopses in "
            f"{time.monotonic() - t0:.2f}s ({args.out_gz.stat().st_size/1e3:.1f} KB gz)"
        )
        return

    base = json.loads(args.base_snapshot.read_text(encoding="utf-8"))
    con = duckdb.connect(str(args.db), read_only=True)

    # Index story metadata and unit slices from DuckDB cache
    story_meta_by_id: dict[str, dict[str, Any]] = {}
    work_meta_by_key: dict[str, dict[str, Any]] = {}
    ordered_ids_by_work: dict[str, list[str]] = {}
    idx_of_by_work: dict[str, dict[str, int]] = {}
    unit_rows_by_work: dict[str, dict[str, dict[str, Any]]] = {}
    clean_text_by_sid: dict[str, str] = {}
    raw_text_by_sid: dict[str, str] = {}

    for w in base["works"]:
        wk = w["work_key"]
        work_meta_by_key[wk] = w
        ed_sql = ", ".join(f"'{e}'" for e in w["edition_ids"])
        rows = con.execute(
            f"SELECT id, edition_id, pos, ref, text FROM silver_units WHERE edition_id IN ({ed_sql}) ORDER BY edition_id, pos"
        ).fetchall()
        oids = [r[0] for r in rows]
        iof = {u: i for i, u in enumerate(oids)}
        by_id = {r[0]: {"id": r[0], "edition_id": r[1], "pos": r[2], "ref": r[3], "text": r[4] or ""} for r in rows}
        ordered_ids_by_work[wk] = oids
        idx_of_by_work[wk] = iof
        unit_rows_by_work[wk] = by_id
        for st in w["stories"]:
            st["dossier_ids"] = []
            story_meta_by_id[st["id"]] = st
            s0, s1 = iof.get(st["start_unit_id"]), iof.get(st["end_unit_id"])
            if s0 is not None and s1 is not None:
                lo, hi = min(s0, s1), max(s0, s1)
                raw_parts = [by_id[u]["text"] for u in oids[lo : hi + 1]]
                clean_parts = [analysis_units.clean_text(t) for t in raw_parts if t.strip()]
                raw_text_by_sid[st["id"]] = "\n".join(raw_parts)
                clean_text_by_sid[st["id"]] = "\n".join(p for p in clean_parts if p.strip())

    # Load all 843 cached story parses (dev11 + heldout + rem6)
    with gzip.open(args.scratch / "dev11_ud_parses.json.gz", "rt", encoding="utf-8") as fh:
        dev11 = json.load(fh)["stories"]
    _normalize_dev11_causal(dev11)
    with gzip.open(args.scratch / "heldout_ud_parses.json.gz", "rt", encoding="utf-8") as fh:
        held = json.load(fh)["stories"]
    with gzip.open(args.scratch / "rem6_ud_parses.json.gz", "rt", encoding="utf-8") as fh:
        rem6 = json.load(fh)["stories"]
    all_stories = dev11 + held + rem6
    story_by_id = {s["id"]: s for s in all_stories}

    # Load all cached M8 Moral-Instruction vectors
    s_moral = embedder.Setting(instruction=lenses.MORAL_INSTRUCTION)
    known_vecs: dict[str, np.ndarray] = {}
    for fn in ("r2_qwen_variants.npz", "r2_heldout_m8.npz", "r2_rem6_m8.npz"):
        known_vecs.update(_load_npz_vecs(args.scratch / fn, s_moral.stored))

    m8_vecs: list[np.ndarray] = []
    for s in all_stories:
        h_clean = embedder.sha256(clean_text_by_sid[s["id"]])
        h_raw = embedder.sha256(raw_text_by_sid.get(s["id"], ""))
        if h_clean in known_vecs:
            m8_vecs.append(s_moral.read(known_vecs[h_clean]))
        elif h_raw in known_vecs:
            m8_vecs.append(s_moral.read(known_vecs[h_raw]))
        else:
            raise KeyError(f"Missing M8 vector for {s['id']}")

    # 1. Run 3-lens pairwise discovery across all 843 stories / 16 traditions
    m8_hits, m8_all = lenses.score_moral_vectors(all_stories, m8_vecs, min_csls=0.25, limit=18)
    m4b_hits, m4b_all = lenses.score_ethical_frames(all_stories, limit=10)
    m3_hits, _ = lenses.score_action_causal(all_stories, limit=10)
    m6b_hits, m6b_all = lenses.score_concrete_motifs(all_stories, limit=12)

    dossiers_out: list[dict[str, Any]] = []
    seen_story_pairs: set[tuple[str, str, str]] = set()

    # Keep validated high-precision Track A ordered narrative alignments from base snapshot (ratio >= 1.75)
    # and refresh their actors/places cleanly when matching cached stories exist!
    for d in base.get("dossiers", []):
        if not d.get("track", "").startswith("A_") or (d.get("ratio") or 0.0) < 1.75:
            continue
        lid = d["left"].get("story_id")
        rid = d["right"].get("story_id")
        cmp = dict(d.get("comparison") or {})
        if lid in story_by_id and rid in story_by_id:
            clean_cmp = _compare_cached_stories(story_by_id[lid], story_by_id[rid])
            cmp["left_actors"] = clean_cmp["left_actors"]
            cmp["right_actors"] = clean_cmp["right_actors"]
            cmp["left_places_objects"] = clean_cmp["left_places_objects"]
            cmp["right_places_objects"] = clean_cmp["right_places_objects"]
        else:
            cmp.setdefault("left_places_objects", [])
            cmp.setdefault("right_places_objects", [])
        new_d = {
            **d,
            "lens": "plot",
            "sublens": "plot_ordered",
            "evidence": [f"{d['ratio']:.2f}× shuffled null", f"{d.get('n_pairs', 0)} ordered beats"],
            "comparison": cmp,
        }
        dossiers_out.append(new_d)
        for sid in (lid, rid):
            if sid and sid in story_meta_by_id and new_d["id"] not in story_meta_by_id[sid]["dossier_ids"]:
                story_meta_by_id[sid]["dossier_ids"].append(new_d["id"])

    def _add_lens_hits(hits: list[dict[str, Any]], lens_group: str, sublens: str, track_tag: str) -> None:
        for rank, h in enumerate(hits, 1):
            sa, sb = all_stories[h["i"]], all_stories[h["j"]]
            key_p = (lens_group, min(sa["id"], sb["id"]), max(sa["id"], sb["id"]))
            if key_p in seen_story_pairs:
                continue
            seen_story_pairs.add(key_p)
            sma, smb = story_meta_by_id[sa["id"]], story_meta_by_id[sb["id"]]
            split_tag = "dev" if (sma["split"] == "dev" and smb["split"] == "dev") else (
                "held_out" if (sma["split"] == "held_out" and smb["split"] == "held_out") else "cross"
            )
            did = f"r2:{sublens}:{rank:02d}:{sa['work_key']}--{sb['work_key']}"
            l_units = _story_units_slice(sma, ordered_ids_by_work[sa["work_key"]], idx_of_by_work[sa["work_key"]], unit_rows_by_work[sa["work_key"]])
            r_units = _story_units_slice(smb, ordered_ids_by_work[sb["work_key"]], idx_of_by_work[sb["work_key"]], unit_rows_by_work[sb["work_key"]])
            d_obj = {
                "id": did,
                "split": split_tag,
                "track": track_tag,
                "lens": lens_group,
                "sublens": sublens,
                "score": float(h["score"]),
                "ratio": h.get("sw_ratio"),
                "null_mean": None,
                "null_max": None,
                "n_pairs": h.get("sw_pairs"),
                "evidence": list(h.get("evidence") or []),
                "left": {
                    "work_key": sa["work_key"],
                    "work_title": sma["work_title"],
                    "tradition": sa["tradition"],
                    "edition_id": sma["edition_id"],
                    "span": sa["ref_span"],
                    "mode": sa["mode"],
                    "start_unit_id": sma["start_unit_id"],
                    "end_unit_id": sma["end_unit_id"],
                    "story_id": sa["id"],
                    "parsed_words": int(sa["word_count"]),
                    "units": l_units,
                },
                "right": {
                    "work_key": sb["work_key"],
                    "work_title": smb["work_title"],
                    "tradition": sb["tradition"],
                    "edition_id": smb["edition_id"],
                    "span": sb["ref_span"],
                    "mode": sb["mode"],
                    "start_unit_id": smb["start_unit_id"],
                    "end_unit_id": smb["end_unit_id"],
                    "story_id": sb["id"],
                    "parsed_words": int(sb["word_count"]),
                    "units": r_units,
                },
                "aligned_pairs": [],
                "comparison": _compare_cached_stories(sa, sb),
            }
            dossiers_out.append(d_obj)
            for sid in (sa["id"], sb["id"]):
                if did not in story_meta_by_id[sid]["dossier_ids"]:
                    story_meta_by_id[sid]["dossier_ids"].append(did)

    _add_lens_hits(m8_hits, "moral", "moral_implicit", "L1_moral_implicit")
    _add_lens_hits(m4b_hits, "moral", "moral_explicit", "L1_moral_explicit")
    _add_lens_hits(m3_hits, "plot", "plot_action", "L2_plot_action")
    _add_lens_hits(m6b_hits, "motif", "motif_concrete", "L3_motif_concrete")

    # 2. Multi-tradition archetypes (tradition-balanced NMF on M8 + 2-cores on M4b & M6b)
    nmf_moral = lenses.cluster_archetypes_nmf(
        all_stories, m8_all, k=28, min_edge=0.06, min_loading=0.28, min_traditions=4, balance_traditions=True
    )
    cores_ethics = lenses.cluster_graph_cores(all_stories, m4b_all, k_mutual=10, min_score=0.05, min_traditions=3)
    cores_motif = lenses.cluster_graph_cores(all_stories, m6b_all, k_mutual=10, min_score=0.02, min_traditions=3)

    def _serialize_archetypes(clusters: list[dict[str, Any]], lens_name: str, method: str) -> list[dict[str, Any]]:
        out = []
        for idx, cl in enumerate(clusters, 1):
            title, is_display_label = _pick_display_title(lens_name, cl["lead_members"], cl["signature"])
            members_out = []
            for m in cl["lead_members"]:
                st = all_stories[m["story_idx"]]
                sm = story_meta_by_id[st["id"]]
                members_out.append({
                    "story_id": st["id"],
                    "tradition": m["tradition"],
                    "work_key": m["work_key"],
                    "work_title": sm["work_title"],
                    "edition_id": sm["edition_id"],
                    "ref_span": m["ref_span"],
                    "start_unit_id": sm["start_unit_id"],
                    "end_unit_id": sm["end_unit_id"],
                    "mode": m["mode"],
                    "weight": m["weight"],
                    "agents": m["agents"],
                    "places_objects": m["places_objects"],
                    "moral_qualities": [q for q, _ in st.get("normative", {}).get("eval_lexicon", [])[:4]],
                    "excerpt": clean_text_by_sid[st["id"]][:260].replace("\n", " "),
                })
            out.append({
                "id": f"arch:{lens_name}:{idx:02d}",
                "lens": lens_name,
                "method": method,
                "display_title": title,
                "display_only_title": is_display_label,
                "n_traditions": cl["n_traditions"],
                "traditions": cl["traditions"],
                "n_stories": cl["n_stories"],
                "density": cl.get("density"),
                "mean_weight": cl.get("mean_weight"),
                "signature": cl["signature"],
                "members": members_out,
            })
        return out

    archetypes_out = (
        _serialize_archetypes(nmf_moral["clusters"], "moral", "symmetric_nmf")
        + _serialize_archetypes(cores_ethics, "ethics", "graph_2core")
        + _serialize_archetypes(cores_motif, "motif", "graph_2core")
    )

    # 3. 16-Tradition Structural Map derived from archetype/cluster profiles
    tradition_map = lenses.build_tradition_map(
        all_stories,
        clusters_by_lens={
            "moral": nmf_moral["clusters"],
            "ethics": cores_ethics,
            "motif": cores_motif,
        },
        nmf_loadings_by_lens={"moral": nmf_moral["loadings"]},
        n_groups=5,
    )

    n_synopses = _attach_synopses(dossiers_out, args.synopses)

    counts = {
        "works": len(base["works"]),
        "traditions": len(tradition_map["traditions"]),
        "stories": sum(w["story_count"] for w in base["works"]),
        "resumptions": sum(w["resumption_count"] for w in base["works"]),
        "dossiers": len(dossiers_out),
        "synopses": n_synopses,
        "dev_dossiers": sum(1 for d in dossiers_out if d["split"] == "dev"),
        "held_out_dossiers": sum(1 for d in dossiers_out if d["split"] == "held_out"),
        "cross_dossiers": sum(1 for d in dossiers_out if d["split"] == "cross"),
        "archetypes": len(archetypes_out),
        "moral_archetypes": sum(1 for a in archetypes_out if a["lens"] == "moral"),
        "ethics_archetypes": sum(1 for a in archetypes_out if a["lens"] == "ethics"),
        "motif_archetypes": sum(1 for a in archetypes_out if a["lens"] == "motif"),
    }

    snapshot = {
        "generated_at": datetime.now(UTC).isoformat(),
        "pipeline": "r2-lenses-v2",
        "method_summary": (
            "Three independent cross-tradition lenses (Moral/Theme via Moral-Instruction Qwen3-8B + "
            "UD ethical frames; Plot/Action via ordered alignment + action-causal graphs; Concrete Motif "
            "via >=3 distinct physical objects) plus tradition-balanced Symmetric NMF and 2-core multi-tradition "
            "archetype clustering across all 27 canonical English works (16 independent traditions)."
        ),
        "counts": counts,
        "works": base["works"],
        "dossiers": dossiers_out,
        "archetypes": archetypes_out,
        "tradition_map": tradition_map,
    }

    raw_bytes = json.dumps(snapshot, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(raw_bytes)
    args.out_gz.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out_gz, "wb", compresslevel=9) as gz:
        gz.write(raw_bytes)

    print(
        f"Wrote R2 snapshot in {time.monotonic() - t0:.1f}s: "
        f"{len(raw_bytes)/1e6:.2f} MB json, {args.out_gz.stat().st_size/1e3:.1f} KB gz"
    )
    print(f"Counts: {counts}")
    print("\n=== ARCHETYPES IN SNAPSHOT ===")
    for a in archetypes_out:
        tag = "[display]" if a["display_only_title"] else "[auto]"
        print(f"  {a['id']:14s} | {a['n_traditions']}T | {tag:9s} {a['display_title']}")
        print(f"    traditions: {', '.join(a['traditions'])}")


if __name__ == "__main__":
    main()
