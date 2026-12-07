"""Build a self-contained R1 discovery snapshot (stories, resumptions, dossiers) from Unity Catalog.

Reads `sutra.silver.editions`, `sutra.silver.units`, and `sutra.enrichment.embeddings` through
DuckDB + Unity Catalog credential vending (zero Databricks compute cost), runs the validated
5-step `sutra.discovery.dossier` pipeline separately on the English DEVELOPMENT works (17) and
HELD_OUT works (10), and writes one compact JSON file for the reader API.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from sutra.discovery import actors, discourse, dossier
from sutra.initial import DEVELOPMENT, ENUMA_ELISH, GILGAMESH, HELD_OUT
from sutra.uc import connect

# Multi-tablet works grouped as single ordered narrative streams (matches R1 evaluation).
WORK_GROUPS: dict[str, tuple[str, ...]] = {
    "gilgamesh": GILGAMESH,
    "enuma-elish": ENUMA_ELISH,
}

# Editions excluded from English-stream discovery because they are non-English originals or
# duplicate translations of an already-included English witness (kept in corpus reader & graph).
NON_ENGLISH_OR_DUP = frozenset({
    "wlc-genesis",
    "kjva-genesis",
    "tlg001-hesiod-grc",
    "mn-pli",
    "kjva-mark",
    "tr-mark",
    "wlc-exodus",
    "tr-matthew",
    "dn16-pli",
})


def load_split_vectors(npz_path: Path | None) -> dict[str, np.ndarray]:
    if not npz_path or not npz_path.is_file():
        return {}
    data = np.load(npz_path)
    return {k: np.asarray(data[k], dtype=np.float32) for k in data.files}


def _stream_definitions(split: str, editions_by_id: dict[str, dict[str, Any]]) -> list[tuple[str, str, str, list[str]]]:
    """Return `(work_key, work_title, tradition, edition_ids)` for English streams in a split."""
    raw_ids = DEVELOPMENT if split == "dev" else HELD_OUT
    grouped_members = {ed for eds in WORK_GROUPS.values() for ed in eds}
    streams: list[tuple[str, str, str, list[str]]] = []
    emitted_groups: set[str] = set()

    for ed_id in raw_ids:
        if ed_id in NON_ENGLISH_OR_DUP:
            continue
        if ed_id in grouped_members:
            gname = next(k for k, v in WORK_GROUPS.items() if ed_id in v)
            if gname in emitted_groups:
                continue
            emitted_groups.add(gname)
            members = [m for m in WORK_GROUPS[gname] if m in editions_by_id]
            if not members:
                continue
            first = editions_by_id[members[0]]
            title = "Epic of Gilgamesh (Tablets I–XII)" if gname == "gilgamesh" else "Enūma Eliš (Tablets I–VII)"
            streams.append((gname, title, first["tradition"], members))
        elif ed_id in editions_by_id:
            ed = editions_by_id[ed_id]
            streams.append((ed_id, ed["work"], ed["tradition"], [ed_id]))
    return streams


def _serialize_unit_brief(u: dict[str, Any]) -> dict[str, Any]:
    sids = u.get("source_unit_ids") or []
    return {
        "id": u["id"],
        "ref": u["ref_span"],
        "text": u["text"],
        "words": u["words"],
        "source_unit_id": sids[0] if sids else "",
        "source_unit_ids": list(sids),
    }


def _story_id(work_key: str, idx: int) -> str:
    return f"story:{work_key}:{idx}"


def _serialize_stream(
    work_key: str,
    work_title: str,
    split: str,
    edition_ids: list[str],
    stream: dict[str, Any],
) -> dict[str, Any]:
    stories_out = []
    for st in stream["stories"]:
        units = st["units"]
        all_source_ids = [sid for u in units for sid in (u.get("source_unit_ids") or [])]
        stories_out.append({
            "id": _story_id(work_key, st["story_idx"]),
            "story_idx": st["story_idx"],
            "work_key": work_key,
            "work_title": work_title,
            "tradition": stream["tradition"],
            "split": split,
            "edition_id": edition_ids[0],
            "edition_ids": edition_ids,
            "ref_span": st["ref_span"],
            "mode": st["mode"],
            "unit_count": len(units),
            "word_count": sum(u["words"] for u in units),
            "start_unit_id": all_source_ids[0] if all_source_ids else "",
            "end_unit_id": all_source_ids[-1] if all_source_ids else "",
            "preview": st["preview"],
            "dossier_ids": [],
        })

    # Serialize interrupted-story resumptions (`first`, `second` are indices into `stream["stories"]`).
    stories_raw = stream["stories"]
    resumptions_out = []
    for r in stream["resumptions"][:12]:
        first_idx, second_idx = r.get("first"), r.get("second")
        if first_idx is None or second_idx is None:
            continue
        if not (0 <= first_idx < len(stories_raw) and 0 <= second_idx < len(stories_raw)):
            continue
        part_items = []
        for s_idx in (first_idx, second_idx):
            st = stories_raw[s_idx]
            seg_units = st["units"]
            sids = [sid for u in seg_units for sid in (u.get("source_unit_ids") or [])]
            part_items.append({
                "story_id": _story_id(work_key, st["story_idx"]),
                "ref_span": st["ref_span"],
                "start_unit_id": sids[0] if sids else "",
                "end_unit_id": sids[-1] if sids else "",
                "preview": st["preview"][:140],
            })
        resumptions_out.append({
            "work_key": work_key,
            "work_title": work_title,
            "tradition": stream["tradition"],
            "split": split,
            "parts": part_items,
            "gap_units": int(r.get("gap_units") or 0),
            "similarity": round(float(r["similarity"]), 3) if r.get("similarity") is not None else None,
            "bridge_score": round(float(r["score"]), 3) if r.get("score") is not None else None,
            "shared_tokens": list(r.get("shared") or [])[:8],
        })

    return {
        "work_key": work_key,
        "work_title": work_title,
        "tradition": stream["tradition"],
        "split": split,
        "edition_ids": edition_ids,
        "unit_count": len(stream["units"]),
        "quarantined_count": stream["quarantined"],
        "story_count": len(stories_out),
        "resumption_count": len(resumptions_out),
        "stories": stories_out,
        "resumptions": resumptions_out,
    }


def _match_story_id(stream: dict[str, Any], work_key: str, span_units: list[dict[str, Any]]) -> str | None:
    if not span_units:
        return None
    target_ids = {u["id"] for u in span_units}
    best_idx = None
    best_overlap = 0
    for st in stream["stories"]:
        overlap = sum(1 for u in st["units"] if u["id"] in target_ids)
        if overlap > best_overlap:
            best_overlap = overlap
            best_idx = st["story_idx"]
    return _story_id(work_key, best_idx) if best_idx is not None else None


def _serialize_dossier(
    dossier_id: str,
    split: str,
    full: dict[str, Any],
    meta_by_key: dict[str, tuple[str, list[str]]],
    streams: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    lk, rk = full["left_key"], full["right_key"]
    l_title, l_eds = meta_by_key[lk]
    r_title, r_eds = meta_by_key[rk]
    lu = full["left_units"]
    ru = full["right_units"]
    l_sids = [sid for u in lu for sid in (u.get("source_unit_ids") or [])]
    r_sids = [sid for u in ru for sid in (u.get("source_unit_ids") or [])]

    aligned_pairs = []
    if full.get("top_aligned"):
        lu_by_ref = {u["ref_span"]: u for u in lu}
        ru_by_ref = {u["ref_span"]: u for u in ru}
        for score, lref, ltxt, rref, rtxt in full["top_aligned"]:
            l_u = lu_by_ref.get(lref)
            r_u = ru_by_ref.get(rref)
            aligned_pairs.append({
                "score": score,
                "left_ref": lref,
                "left_text": l_u["text"] if l_u else ltxt,
                "left_unit_id": (l_u["source_unit_ids"][0] if l_u and l_u.get("source_unit_ids") else ""),
                "right_ref": rref,
                "right_text": r_u["text"] if r_u else rtxt,
                "right_unit_id": (r_u["source_unit_ids"][0] if r_u and r_u.get("source_unit_ids") else ""),
            })

    return {
        "id": dossier_id,
        "split": split,
        "track": full["track"],
        "left": {
            "work_key": lk,
            "work_title": l_title,
            "tradition": full["left_trad"],
            "edition_id": l_eds[0],
            "span": full["left_span"],
            "mode": full.get("left_mode") or "narrative",
            "start_unit_id": l_sids[0] if l_sids else "",
            "end_unit_id": l_sids[-1] if l_sids else "",
            "story_id": _match_story_id(streams[lk], lk, lu),
            "parsed_words": full.get("left_parsed_words", 0),
            "units": [_serialize_unit_brief(u) for u in lu[:24]],
        },
        "right": {
            "work_key": rk,
            "work_title": r_title,
            "tradition": full["right_trad"],
            "edition_id": r_eds[0],
            "span": full["right_span"],
            "mode": full.get("right_mode") or "narrative",
            "start_unit_id": r_sids[0] if r_sids else "",
            "end_unit_id": r_sids[-1] if r_sids else "",
            "story_id": _match_story_id(streams[rk], rk, ru),
            "parsed_words": full.get("right_parsed_words", 0),
            "units": [_serialize_unit_brief(u) for u in ru[:24]],
        },
        "score": full["score"],
        "ratio": full.get("ratio"),
        "null_mean": full.get("null_mean"),
        "null_max": full.get("null_max"),
        "n_pairs": full.get("n_pairs"),
        "aligned_pairs": aligned_pairs,
        "comparison": full["comparison"],
    }


_WORD_RE = re.compile(r"[A-Za-z]{4,}")
_LEX_STOP = frozenset({
    "that", "this", "with", "from", "have", "were", "they", "them", "their", "there", "which",
    "when", "what", "will", "would", "shall", "should", "into", "unto", "upon", "then", "than",
    "also", "some", "such", "been", "being", "said", "saying", "came", "come", "went", "made",
    "make", "take", "took", "give", "gave", "know", "knew", "like", "more", "most", "much",
    "many", "only", "over", "after", "before", "where", "while", "because", "therefore", "these",
    "those", "your", "ours", "thee", "thou", "thine", "hath", "doth", "shalt", "wilt", "here",
    "about", "again", "against", "among", "very", "even", "through", "down", "away", "every",
})


def _fast_comparison(hit: dict[str, Any]) -> dict[str, Any]:
    """Fast lexical + discourse comparison for discoveries beyond the CPU Stanza budget."""
    lu, ru = hit["left_units"][:12], hit["right_units"][:12]
    ml = discourse.profile_spans(lu, window=len(lu), stride=max(1, len(lu)))[0]["mode"] if lu else "narrative"
    mr = discourse.profile_spans(ru, window=len(ru), stride=max(1, len(ru)))[0]["mode"] if ru else "narrative"

    def _terms(units: list[dict[str, Any]]) -> list[str]:
        c: Counter[str] = Counter()
        for u in units:
            for w in _WORD_RE.findall(u["text"].lower()):
                if w not in _LEX_STOP and w not in actors._CONCEPT_STOP:
                    c[w] += 1
        return [w for w, _ in c.most_common(15)]

    lc, rc = set(_terms(lu)), set(_terms(ru))
    return {
        **hit,
        "left_parsed_words": sum(u["words"] for u in lu),
        "right_parsed_words": sum(u["words"] for u in ru),
        "comparison": {
            "left": f"{hit['left_key']} [{hit['left_span']}]",
            "right": f"{hit['right_key']} [{hit['right_span']}]",
            "discourse_modes": (ml, mr),
            "shared_action_verbs": [],
            "left_only_verbs": [],
            "right_only_verbs": [],
            "shared_concepts": sorted(lc & rc),
            "left_only_concepts": sorted(lc - rc),
            "right_only_concepts": sorted(rc - lc),
            "shared_states": [],
            "left_states": [],
            "right_states": [],
            "left_actors": [],
            "right_actors": [],
            "left_mechanisms": [],
            "right_mechanisms": [],
        },
    }


def build_snapshot(
    out_path: Path,
    *,
    split_vecs_path: Path | None = None,
    max_track_a_dev: int = 12,
    max_track_b_dev: int = 16,
    max_track_a_heldout: int = 8,
    max_track_b_heldout: int = 12,
    stanza_limit_per_split: int = 10,
    max_units_per_side: int = 8,
) -> dict[str, Any]:
    from databricks.sdk import WorkspaceClient

    t0 = time.monotonic()
    split_vecs = load_split_vectors(split_vecs_path)
    print(f"Loaded {len(split_vecs)} cached split-unit vectors.", flush=True)

    con = connect(WorkspaceClient())
    ed_rows = con.execute("SELECT id, work, tradition, edition, language FROM sutra.silver.editions").fetchall()
    editions_by_id = {
        r[0]: {"id": r[0], "work": r[1], "tradition": r[2], "edition": r[3], "language": r[4]}
        for r in ed_rows
    }

    dev_defs = _stream_definitions("dev", editions_by_id)
    ho_defs = _stream_definitions("held_out", editions_by_id)
    all_ed_ids = sorted({ed for _, _, _, eds in (dev_defs + ho_defs) for ed in eds})
    ed_list_sql = ", ".join(f"'{e}'" for e in all_ed_ids)

    print(f"Loading units & vectors for {len(all_ed_ids)} English editions via UC...", flush=True)
    unit_rows = con.execute(
        f"""
        SELECT u.id, u.edition_id, u.pos, u.section, u.ref, u.text, u.input_sha
        FROM sutra.silver.units u
        WHERE u.edition_id IN ({ed_list_sql})
        ORDER BY u.edition_id, u.pos
        """
    ).fetchall()

    units_by_ed: dict[str, list[dict[str, Any]]] = defaultdict(list)
    shas_needed: set[str] = set()
    sha_by_uid: dict[str, str] = {}
    for uid, eid, pos, sec, ref, text, isha in unit_rows:
        units_by_ed[eid].append({"id": uid, "edition_id": eid, "pos": pos, "section": sec, "ref": ref, "text": text})
        if isha:
            shas_needed.add(isha)
            sha_by_uid[uid] = isha

    print(f"Loaded {len(unit_rows)} raw units ({len(shas_needed)} unique texts). Fetching embeddings...", flush=True)
    emb_rows = con.execute(
        f"""
        SELECT DISTINCT e.input_sha, e.vector
        FROM sutra.enrichment.embeddings e
        JOIN sutra.silver.units u ON u.input_sha = e.input_sha
        WHERE u.edition_id IN ({ed_list_sql})
        """
    ).fetchall()
    vec_by_sha = {r[0]: np.asarray(r[1], dtype=np.float32) for r in emb_rows}
    vec_by_uid = {uid: vec_by_sha[sha] for uid, sha in sha_by_uid.items() if sha in vec_by_sha}
    print(f"Fetched {len(vec_by_sha)} distinct vectors in {time.monotonic() - t0:.1f}s.", flush=True)

    annotator = dossier.RecordingStanza()
    works_out: list[dict[str, Any]] = []
    dossiers_out: list[dict[str, Any]] = []
    stories_by_id: dict[str, dict[str, Any]] = {}

    for split, defs, lim_a, lim_b in [
        ("dev", dev_defs, max_track_a_dev, max_track_b_dev),
        ("held_out", ho_defs, max_track_a_heldout, max_track_b_heldout),
    ]:
        print(f"\n=== Processing {split} split ({len(defs)} works) ===", flush=True)
        streams: dict[str, dict[str, Any]] = {}
        meta_by_key: dict[str, tuple[str, list[str]]] = {}
        for wk, wtitle, trad, eds in defs:
            pairs = [(eid, units_by_ed[eid]) for eid in eds]
            st = dossier.prepare_stream(wk, trad, pairs, vec_by_uid, split_vecs)
            streams[wk] = st
            meta_by_key[wk] = (wtitle, eds)
            ser = _serialize_stream(wk, wtitle, split, eds, st)
            works_out.append(ser)
            for s_item in ser["stories"]:
                stories_by_id[s_item["id"]] = s_item
            print(
                f"  {wk:20s}: {ser['unit_count']:4d} units -> {ser['story_count']:3d} stories, {ser['resumption_count']:2d} resumptions",
                flush=True,
            )

        hits_a = dossier.discover_narrative_alignments(streams, min_ratio=1.55)[:lim_a]
        hits_b = dossier.discover_story_matches(streams, max_per_tradition_pair=2, limit=lim_b)
        print(f"  Track A hits: {len(hits_a)} | Track B hits: {len(hits_b)}", flush=True)

        # Deduplicate Track B hits that already overlap strongly with a Track A hit on the same pair.
        seen_track_a = {tuple(sorted((h["left_key"], h["right_key"]))) for h in hits_a}
        selected_hits = list(hits_a)
        for h in hits_b:
            pair = tuple(sorted((h["left_key"], h["right_key"])))
            if pair in seen_track_a and len(selected_hits) >= lim_a + 10:
                continue
            selected_hits.append(h)

        print(
            f"  Building dossiers for {len(selected_hits)} discoveries (Stanza on top {min(stanza_limit_per_split, len(selected_hits))})...",
            flush=True,
        )
        for idx, hit in enumerate(selected_hits, 1):
            t_hit = time.monotonic()
            if idx <= stanza_limit_per_split:
                built = dossier.build_dossier(hit, annotator, max_units_per_side=max_units_per_side)
                tag = "stanza"
            else:
                built = _fast_comparison(hit)
                tag = "lexical"
            did = f"{split}:{'A' if hit['track'].startswith('A') else 'B'}:{idx:02d}:{hit['left_key']}--{hit['right_key']}"
            ser_d = _serialize_dossier(did, split, built, meta_by_key, streams)
            dossiers_out.append(ser_d)
            for side in ("left", "right"):
                sid = ser_d[side]["story_id"]
                if sid and sid in stories_by_id and did not in stories_by_id[sid]["dossier_ids"]:
                    stories_by_id[sid]["dossier_ids"].append(did)
            print(
                f"    [{idx:02d}/{len(selected_hits):02d}] {did} ({tag}, {time.monotonic() - t_hit:.1f}s)",
                flush=True,
            )

    payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "pipeline": "r1-dossier-v1",
        "method_summary": (
            "Generic unit normalization + per-edition mean centering + CSLS calibration + "
            "blind multiscale story extraction (peaks + lexical/persistence continuity) + "
            "Track A Smith-Waterman (shuffled null) & Track B story-to-story CSLS + "
            "selective Stanza actor/action/concept dossiers."
        ),
        "counts": {
            "works": len(works_out),
            "stories": sum(w["story_count"] for w in works_out),
            "resumptions": sum(w["resumption_count"] for w in works_out),
            "dossiers": len(dossiers_out),
            "dev_dossiers": sum(1 for d in dossiers_out if d["split"] == "dev"),
            "held_out_dossiers": sum(1 for d in dossiers_out if d["split"] == "held_out"),
        },
        "works": works_out,
        "dossiers": dossiers_out,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"\nWrote {out_path} ({size_mb:.2f} MB) in {time.monotonic() - t0:.1f}s.", flush=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(".local/discoveries.json"))
    parser.add_argument("--split-vecs", type=Path, default=None)
    args = parser.parse_args()
    build_snapshot(args.out, split_vecs_path=args.split_vecs)


if __name__ == "__main__":
    main()
