"""Route handlers for the Databricks-backed Sutra Orbis Mana reader API.

Preserves all existing reader endpoints (`/api/catalog`, `/api/sections`, `/api/units`,
`/api/search`, `/api/selection`, `/api/matches`, `/api/compare`, `/api/graph`, `/api/lineage`,
`/api/inputs`, `/api/translations`, `/api/compositions`, `/api/participants`, `/api/events`,
`/api/alignment`, `/api/diff`) and adds the R1 comparative discovery endpoints:
  - `GET /api/discoveries`
  - `GET /api/dossier?id=...`
  - `GET /api/stories`
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from datetime import UTC, datetime
from typing import Any

import numpy as np

from sutra import catalog
from sutra.research import metrics

from .store import ReaderStore

_TABLETS = ("I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII")
DEV_SET = frozenset({
    "gen-jps", "wlc-genesis", "kjva-genesis",
    *(f"ebl-4-{t}-en" for t in _TABLETS),
    "tlg001-hesiod-en", "tlg001-hesiod-grc", "popol", "nihongi1", "prose-edda",
    "bundahishn", "mn-en", "mn-pli", "dhammapada", "mark", "kjva-mark", "tr-mark",
    "q-pick", "dao", "analects-legge", "dead", "gita-arnold", "john-mandaean", "uttara-jacobi",
})
HELD_OUT_SET = frozenset({
    "jps-exodus", "wlc-exodus", "ebl-1-I-en",
    *(f"ebl-2-{t}-en" for t in _TABLETS[:7]),
    "sumer", "poetic-edda", "hymn-2", "matt", "tr-matthew", "dn16-en", "dn16-pli", "zhuangzi", "yasna",
})
DEFAULT_SPACE = "qwen3-8b (4096d)"
_CHUNK_SUFFIX_RE = re.compile(r"#\d+")
_PROSE_EDDA_SLUG_RE = re.compile(r"\b(foreword|gylfe_after|brage_after|gylfe_[A-Z]+|brage_[A-Z]+|poet_[a-z]+)\b")


def _humanize_prose_edda_slug(match: re.Match[str]) -> str:
    slug = match.group(1)
    if slug == "foreword":
        return "Foreword"
    if slug == "gylfe_after":
        return "Afterword to the Fooling of Gylfe"
    if slug == "brage_after":
        return "Afterword to Brage's Talk"
    if slug.startswith("gylfe_"):
        return f"The Fooling of Gylfe {slug[6:]}"
    if slug.startswith("brage_"):
        return f"Brage's Talk {slug[6:]}"
    if slug.startswith("poet_"):
        return f"Poetic Diction: {slug[5:].replace('_', ' ').title()}"
    return slug


def format_ref(ref: str) -> str:
    """Clean internal chunk suffixes (#1) and raw HTML anchor slugs for human display."""
    cleaned = _CHUNK_SUFFIX_RE.sub("", ref or "").strip()
    return _PROSE_EDDA_SLUG_RE.sub(_humanize_prose_edda_slug, cleaned)


def format_ref_span(span: str) -> str:
    """Format a start..end citation span cleanly without internal chunk suffixes."""
    if not span:
        return ""
    if ".." not in span:
        return format_ref(span)
    left_raw, right_raw = span.split("..", 1)
    left, right = format_ref(left_raw), format_ref(right_raw)
    if left == right:
        return left
    # Shorten identical section prefixes on the right side (e.g. "The Fooling of Gylfe VIII ¶14 – ¶19").
    if " ¶" in left and " ¶" in right:
        l_sec, _ = left.rsplit(" ¶", 1)
        r_sec, r_par = right.rsplit(" ¶", 1)
        if l_sec == r_sec:
            return f"{left} – ¶{r_par}"
    return f"{left} – {right}"


def _edition_dto(row: dict[str, Any], indexed_counts: dict[str, int] | None = None) -> dict[str, Any]:
    eid = row["id"]
    total = int(row.get("total") if row.get("total") is not None else (row.get("units") or 0))
    readable = int(row.get("readable") if row.get("readable") is not None else (row.get("readable_units") or total))
    indexed = int(indexed_counts.get(eid, 0)) if indexed_counts is not None else int(row.get("indexed") or 0)
    return {
        "id": eid,
        "work": row.get("work") or eid,
        "tradition": row.get("tradition") or "",
        "family": row.get("family") or "",
        "edition": row.get("edition") or "",
        "language": row.get("language") or "",
        "rights": row.get("rights") or "",
        "status": row.get("status") or "",
        "digest": row.get("artifact_sha256") or "",
        "url": row.get("url") or "",
        "total": total,
        "readable": readable,
        "facsimile": False,
        "indexed": indexed,
        "expected": row.get("inventory_records"),
        "expected_readable": row.get("readable_units"),
        "source": row.get("source") or "",
        "run": int(row["job_run_id"]) if row.get("job_run_id") is not None else 0,
        "split": "dev" if eid in DEV_SET else ("held_out" if eid in HELD_OUT_SET else "other"),
    }


def _unit_dto(row: dict[str, Any], locators: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    out = {
        "id": row["id"],
        "edition_id": row["edition_id"],
        "pos": int(row["pos"]),
        "section": row.get("section") or "",
        "ref": format_ref(row["ref"]),
        "text": row.get("text") or "",
    }
    if locators and row["id"] in locators:
        out["locator"] = locators[row["id"]]
    return out


def _locators_for(store: ReaderStore, unit_ids: list[str]) -> dict[str, dict[str, Any]]:
    if not unit_ids:
        return {}
    placeholders = ", ".join("?" for _ in unit_ids)
    rows = store.query_dicts(
        f"SELECT unit_id, locator FROM silver_locators WHERE unit_id IN ({placeholders})",
        unit_ids,
    )
    out: dict[str, dict[str, Any]] = {}
    for r in rows:
        raw = r.get("locator")
        if not raw:
            continue
        try:
            parsed = json.loads(raw) if isinstance(raw, str) else raw
            out[r["unit_id"]] = parsed if isinstance(parsed, dict) else {"ref": parsed}
        except json.JSONDecodeError:
            out[r["unit_id"]] = {"ref": str(raw)}
    return out


def handle_catalog(store: ReaderStore) -> dict[str, Any]:
    ed_rows = store.query_dicts(
        """
        SELECT e.*,
               COUNT(u.id) AS total,
               COUNT(CASE WHEN LENGTH(TRIM(u.text)) > 0 THEN 1 END) AS readable
        FROM silver_editions e
        LEFT JOIN silver_units u ON u.edition_id = e.id
        GROUP BY ALL
        ORDER BY e.tradition, e.work, e.edition
        """
    )
    idx_rows = store.query_dicts(
        """
        SELECT u.edition_id, COUNT(DISTINCT u.id) AS indexed
        FROM silver_units u
        JOIN enrichment_embedding_meta m ON m.input_sha = u.input_sha
        GROUP BY u.edition_id
        """
    )
    indexed_counts = {r["edition_id"]: int(r["indexed"]) for r in idx_rows}
    editions = [_edition_dto(r, indexed_counts) for r in ed_rows]

    gaps: list[str] = []
    seen_gaps: set[str] = set()
    for r in ed_rows:
        raw_gaps = r.get("gaps")
        if not raw_gaps:
            continue
        try:
            items = json.loads(raw_gaps) if isinstance(raw_gaps, str) else raw_gaps
        except json.JSONDecodeError:
            items = [str(raw_gaps)]
        for g in items or []:
            if g and g not in seen_gaps:
                seen_gaps.add(g)
                gaps.append(str(g))

    roster = store.roster()
    return {
        "editions": editions,
        "traditions": catalog.build_hierarchy(editions, roster),
        "roster": roster,
        "missing": [],
        "gaps": gaps,
        "failures": [],
    }


def handle_sections(store: ReaderStore, q: dict[str, str]) -> list[dict[str, Any]]:
    edition = q["edition"]
    focus = q.get("focus", "")
    rows = store.query_dicts(
        """
        SELECT COALESCE(section, '') AS section,
               MIN(pos) AS first,
               MAX(pos) AS last,
               MAX(CASE WHEN id = ? THEN 1 ELSE 0 END) AS focused
        FROM silver_units
        WHERE edition_id = ?
        GROUP BY COALESCE(section, '')
        ORDER BY first
        """,
        [focus, edition],
    )
    return [
        {
            "section": r["section"],
            "first": int(r["first"]),
            "last": int(r["last"]),
            "focused": int(r["focused"]),
        }
        for r in rows
    ]


def handle_units(store: ReaderStore, q: dict[str, str]) -> list[dict[str, Any]]:
    edition = q["edition"]
    if "section" in q:
        rows = store.query_dicts(
            "SELECT * FROM silver_units WHERE edition_id = ? AND COALESCE(section, '') = ? ORDER BY pos",
            [edition, q["section"]],
        )
    else:
        rows = store.query_dicts(
            "SELECT * FROM silver_units WHERE edition_id = ? ORDER BY pos",
            [edition],
        )
    locs = _locators_for(store, [r["id"] for r in rows])
    return [_unit_dto(r, locs) for r in rows]


def handle_translations(store: ReaderStore, q: dict[str, str]) -> dict[str, str]:
    edition = q["edition"]
    if "section" in q:
        rows = store.query_dicts(
            """
            SELECT t.unit_id, t.text
            FROM enrichment_translations t
            JOIN silver_units u ON u.id = t.unit_id
            WHERE t.edition_id = ? AND COALESCE(u.section, '') = ?
            """,
            [edition, q["section"]],
        )
    else:
        rows = store.query_dicts(
            "SELECT unit_id, text FROM enrichment_translations WHERE edition_id = ?",
            [edition],
        )
    return {r["unit_id"]: r["text"] for r in rows}


def handle_search(store: ReaderStore, q: dict[str, str]) -> list[dict[str, Any]]:
    term = q.get("q", "").strip().lower()
    if not term:
        return []
    edition = q.get("edition", "")
    skip = max(0, int(q.get("offset", "0") or "0"))
    rows = store.query_dicts(
        """
        SELECT u.id, u.edition_id, u.pos, u.section, u.ref, u.text, e.work, e.edition
        FROM silver_units u
        JOIN silver_editions e ON e.id = u.edition_id
        WHERE (STRPOS(LOWER(u.text), ?) > 0 OR STRPOS(LOWER(e.work || ' ' || u.ref), ?) > 0)
          AND (? = '' OR u.edition_id = ?)
        ORDER BY e.work, e.edition, u.pos
        LIMIT 51 OFFSET ?
        """,
        [term, term, edition, edition, skip],
    )
    return [
        {
            **_unit_dto(r),
            "work": r["work"],
            "edition": r["edition"],
        }
        for r in rows
    ]


def _find_story(store: ReaderStore, story_id: str) -> dict[str, Any] | None:
    snap = store.discoveries()
    for w in snap.get("works", []):
        for st in w.get("stories", []):
            if st["id"] == story_id:
                return st
    return None


def _resolve_selection_rows(store: ReaderStore, key: str, end: str | None) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    if not key:
        raise ValueError("Missing selection id.")

    if key.startswith("story:"):
        st = _find_story(store, key)
        if not st:
            raise KeyError(f"Unknown story: {key}")
        start_id, end_id = st.get("start_unit_id", ""), st.get("end_unit_id", "")
        if not start_id:
            raise KeyError(f"Story has no source units: {key}")
        rows, _ = _resolve_selection_rows(store, start_id, end_id or start_id)
        citation = format_ref_span(st["ref_span"])
        span = {
            "id": key,
            "edition_id": rows[0]["edition_id"],
            "title": st["work_title"],
            "note": f"{citation} · Blindly extracted {st['mode'].replace('_', ' ')} episode ({st['word_count']} words, {st['unit_count']} analytical units).",
            "kind": f"Story · {citation}",
        }
        return rows, span

    first = store.query_one("SELECT * FROM silver_units WHERE id = ?", [key])
    if not first:
        raise KeyError(f"Unknown passage: {key}")
    if end and end != key:
        last = store.query_one("SELECT * FROM silver_units WHERE id = ?", [end])
        if not last:
            raise KeyError(f"Unknown end passage: {end}")
        if last["edition_id"] == first["edition_id"]:
            lo, hi = sorted((int(first["pos"]), int(last["pos"])))
            rows = store.query_dicts(
                "SELECT * FROM silver_units WHERE edition_id = ? AND pos BETWEEN ? AND ? ORDER BY pos",
                [first["edition_id"], lo, hi],
            )
            return rows, None
    return [first], None


def handle_selection(store: ReaderStore, key: str, end: str | None) -> dict[str, Any]:
    rows, span = _resolve_selection_rows(store, key, end)
    ed_row = store.query_one("SELECT * FROM silver_editions WHERE id = ?", [rows[0]["edition_id"]])
    if not ed_row:
        raise KeyError(f"Unknown edition: {rows[0]['edition_id']}")
    locs = _locators_for(store, [r["id"] for r in rows])
    return {
        "id": key,
        "edition": _edition_dto(ed_row),
        "span": span,
        "composition": None,
        "units": [_unit_dto(r, locs) for r in rows],
    }


def handle_inputs(store: ReaderStore, key: str) -> list[dict[str, Any]]:
    row = store.query_one("SELECT input_sha, text FROM silver_units WHERE id = ?", [key])
    if not row or not row.get("input_sha"):
        return []
    meta = store.query_one(
        "SELECT model, input_sha, parts FROM enrichment_embedding_meta WHERE input_sha = ?",
        [row["input_sha"]],
    )
    if not meta:
        return []
    return [
        {
            "part": 0,
            "start": 0,
            "stop": len(row.get("text") or ""),
            "digest": meta["input_sha"],
            "space": meta["model"],
        }
    ]


def handle_lineage(store: ReaderStore, key: str) -> dict[str, Any]:
    rows, _ = _resolve_selection_rows(store, key, None)
    ed_row = store.query_one("SELECT * FROM silver_editions WHERE id = ?", [rows[0]["edition_id"]])
    if not ed_row:
        raise KeyError(f"Unknown edition: {rows[0]['edition_id']}")
    ed = _edition_dto(ed_row)
    parsed_at = str(ed_row.get("parsed_at") or "")
    run_id = int(ed_row["job_run_id"]) if ed_row.get("job_run_id") is not None else 0
    runs = [
        {
            "run": run_id,
            "stage": "extract",
            "scope": ed["id"],
            "started": parsed_at,
            "finished": parsed_at,
            "params": {"source": ed["source"], "code": ed_row.get("source_code_sha") or ""},
            "stats": {"units": ed["total"], "readable": ed["readable"]},
        }
    ]
    return {
        "entity": key,
        "artifact": {
            "url": ed["url"],
            "sha256": ed["digest"],
            "path": f"volumes/sutra/bronze/sources/{ed['digest']}",
        },
        "edition": ed,
        "runs": runs,
    }


def handle_graph(store: ReaderStore, key: str, offset: int) -> dict[str, Any]:
    edges: list[dict[str, Any]] = []
    if key.startswith("edition/"):
        eid = key.removeprefix("edition/")
        ed = store.query_one("SELECT * FROM silver_editions WHERE id = ?", [eid])
        if ed:
            edges.append({
                "label": ed["work"],
                "src": key,
                "dst": f"work/{ed['work']}",
                "target": f"work/{ed['work']}",
                "kind": "edition_of",
                "evidence": f"{ed['edition']} ({ed['language']})",
                "score": None,
                "method": "silver.editions",
            })
            peers = store.query_dicts(
                "SELECT id, work, edition, language FROM silver_editions WHERE work = ? AND id != ?",
                [ed["work"], eid],
            )
            for p in peers:
                edges.append({
                    "label": f"{p['work']} · {p['edition']}",
                    "src": key,
                    "dst": f"edition/{p['id']}",
                    "target": f"edition/{p['id']}",
                    "kind": "parallel_edition",
                    "evidence": p["language"],
                    "score": None,
                    "method": "silver.editions",
                })
    elif key.startswith("work/"):
        work = key.removeprefix("work/")
        eds = store.query_dicts("SELECT id, work, edition, language FROM silver_editions WHERE work = ?", [work])
        for e in eds:
            edges.append({
                "label": f"{e['work']} · {e['edition']}",
                "src": f"edition/{e['id']}",
                "dst": key,
                "target": f"edition/{e['id']}",
                "kind": "edition_of",
                "evidence": e["language"],
                "score": None,
                "method": "silver.editions",
            })
    else:
        # Witness alignments (same work, parallel translations/originals)
        aligns = store.query_dicts(
            """
            SELECT a.src, a.dst, a.ref, a.evidence,
                   u.ref AS target_ref, e.work AS target_work, e.edition AS target_edition
            FROM gold_witness_alignments a
            JOIN silver_units u ON u.id = CASE WHEN a.src = ? THEN a.dst ELSE a.src END
            JOIN silver_editions e ON e.id = u.edition_id
            WHERE a.src = ? OR a.dst = ?
            LIMIT 100
            """,
            [key, key, key],
        )
        for a in aligns:
            target = a["dst"] if a["src"] == key else a["src"]
            edges.append({
                "label": f"{a['target_work']} {a['target_ref']} ({a['target_edition']})",
                "src": a["src"],
                "dst": a["dst"],
                "target": target,
                "kind": "witness_alignment",
                "evidence": a["evidence"],
                "score": None,
                "method": "gold.witness_alignments",
            })

        # Cross-tradition top vector neighbors
        nbrs = store.query_dicts(
            """
            SELECT n.unit_id, n.target_id, n.cosine, n.model,
                   u.ref AS target_ref, e.work AS target_work, e.edition AS target_edition, e.tradition
            FROM gold_neighbors n
            JOIN silver_units u ON u.id = n.target_id
            JOIN silver_editions e ON e.id = u.edition_id
            WHERE n.unit_id = ?
            ORDER BY n.rank
            """,
            [key],
        )
        for n in nbrs:
            edges.append({
                "label": f"{n['target_work']} {n['target_ref']} ({n['tradition']})",
                "src": n["unit_id"],
                "dst": n["target_id"],
                "target": n["target_id"],
                "kind": "semantic_neighbor",
                "evidence": n["target_edition"],
                "score": float(n["cosine"]),
                "method": n["model"],
            })

    page = edges[offset : offset + 50]
    return {"edges": page, "more": len(edges) > offset + 50}


def handle_matches(store: ReaderStore, q: dict[str, str]) -> list[dict[str, Any]]:
    key, end = q.get("id", ""), q.get("end")
    method = q.get("method", "pooled")
    rows, _ = _resolve_selection_rows(store, key, end)
    source_ed = store.query_one("SELECT * FROM silver_editions WHERE id = ?", [rows[0]["edition_id"]])
    if not source_ed:
        raise KeyError("Unknown source edition")

    unit_ids = [r["id"] for r in rows]
    placeholders = ", ".join("?" for _ in unit_ids)

    # Filter conditions on target editions.
    where_parts: list[str] = []
    params: list[Any] = list(unit_ids)
    if q.get("scope", "cross") == "cross":
        where_parts.append("e.tradition != ?")
        params.append(source_ed["tradition"])
    if q.get("works", "different") != "all":
        where_parts.append("e.work != ?")
        params.append(source_ed["work"])
    for field, col in (("tradition", "e.tradition"), ("work", "e.work"), ("language", "e.language"), ("edition", "e.id")):
        if q.get(field):
            where_parts.append(f"{col} = ?")
            params.append(q[field])
    where_sql = (" AND " + " AND ".join(where_parts)) if where_parts else ""

    cand_rows = store.query_dicts(
        f"""
        SELECT n.target_id, MAX(n.cosine) AS max_cos,
               u.edition_id, u.pos, u.ref, u.input_sha,
               e.work, e.edition, e.tradition
        FROM gold_neighbors n
        JOIN silver_units u ON u.id = n.target_id
        JOIN silver_editions e ON e.id = u.edition_id
        WHERE n.unit_id IN ({placeholders}) {where_sql}
        GROUP BY n.target_id, u.edition_id, u.pos, u.ref, u.input_sha, e.work, e.edition, e.tradition
        ORDER BY max_cos DESC
        LIMIT 80
        """,
        params,
    )
    if not cand_rows:
        return []

    # Single-unit selection with pooled/whole: direct cosine order from gold.neighbors is exact.
    if len(rows) == 1 and method in ("pooled", "whole"):
        return [
            {
                "id": c["target_id"],
                "title": f"{c['work']} {c['ref']}",
                "work": c["work"],
                "edition": c["edition"],
                "score": float(c["max_cos"]),
            }
            for c in cand_rows[:30]
        ]

    # Multi-unit range or sequence/ordered/multi reranking: fetch vectors & rerank with shared methods.
    src_shas = [r["input_sha"] for r in rows if r.get("input_sha")]
    cand_shas = [c["input_sha"] for c in cand_rows if c.get("input_sha")]
    vecs = store.vectors_for_shas(src_shas + cand_shas)
    src_vecs = [vecs[r["input_sha"]] for r in rows if r.get("input_sha") in vecs]
    if not src_vecs:
        return [
            {
                "id": c["target_id"],
                "title": f"{c['work']} {c['ref']}",
                "work": c["work"],
                "edition": c["edition"],
                "score": float(c["max_cos"]),
            }
            for c in cand_rows[:30]
        ]

    a = np.stack(src_vecs)
    mean_a = a.mean(axis=0)
    mean_a = mean_a / max(float(np.linalg.norm(mean_a)), 1e-12)
    left_rep = (a, mean_a, mean_a if len(a) == 1 else None)

    scored: list[dict[str, Any]] = []
    # Group contiguous candidates when searching for multi-unit spans (`kind == "window"`).
    if q.get("kind") == "window" and len(rows) > 1:
        by_ed: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for c in cand_rows:
            by_ed[c["edition_id"]].append(c)
        for eid, items in by_ed.items():
            items.sort(key=lambda x: int(x["pos"]))
            # Expand a small window around the highest-scoring cluster in each target edition.
            best_anchor = max(items, key=lambda x: float(x["max_cos"]))
            radius = min(10, max(2, len(rows) // 2))
            win = store.query_dicts(
                "SELECT id, pos, ref, input_sha FROM silver_units WHERE edition_id = ? AND pos BETWEEN ? AND ? ORDER BY pos",
                [eid, max(0, int(best_anchor["pos"]) - radius), int(best_anchor["pos"]) + radius],
            )
            win_vecs_map = store.vectors_for_shas([w["input_sha"] for w in win if w.get("input_sha")])
            b_list = [win_vecs_map[w["input_sha"]] for w in win if w.get("input_sha") in win_vecs_map]
            if not b_list:
                continue
            b = np.stack(b_list)
            mean_b = b.mean(axis=0)
            mean_b = mean_b / max(float(np.linalg.norm(mean_b)), 1e-12)
            scores_dict, _, _ = metrics(left_rep, (b, mean_b, None))
            val = scores_dict.get(method) if scores_dict.get(method) is not None else scores_dict["pooled"]
            scored.append({
                "id": win[0]["id"],
                "title": f"{best_anchor['work']} {win[0]['ref']}–{win[-1]['ref']}",
                "work": best_anchor["work"],
                "edition": best_anchor["edition"],
                "score": float(val),
            })
    else:
        for c in cand_rows:
            v = vecs.get(c["input_sha"])
            if v is None:
                val = float(c["max_cos"])
            else:
                b = v[None, :]
                scores_dict, _, _ = metrics(left_rep, (b, v, v))
                val = scores_dict.get(method) if scores_dict.get(method) is not None else scores_dict["pooled"]
            scored.append({
                "id": c["target_id"],
                "title": f"{c['work']} {c['ref']}",
                "work": c["work"],
                "edition": c["edition"],
                "score": float(val),
            })

    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:30]


def _compute_comparison_diff(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    all_methods = sorted(set(before["scores"]) | set(after["scores"]))
    score_changes = {
        m: {"before": before["scores"].get(m), "after": after["scores"].get(m)}
        for m in all_methods
        if before["scores"].get(m) != after["scores"].get(m)
    }
    b_left, a_left = set(before["unit_ids"]["left"]), set(after["unit_ids"]["left"])
    b_right, a_right = set(before["unit_ids"]["right"]), set(after["unit_ids"]["right"])
    b_pairs = {(p["left"], p["right"]) for p in before["pairs"]}
    a_pairs = {(p["left"], p["right"]) for p in after["pairs"]}
    return {
        "before": {"run": before["run"], "date": before["date"]},
        "after": {"run": after["run"], "date": after["date"]},
        "scores": score_changes,
        "units": {
            "left": {"added": sorted(a_left - b_left), "removed": sorted(b_left - a_left)},
            "right": {"added": sorted(a_right - b_right), "removed": sorted(b_right - a_right)},
        },
        "pairs": {
            "added": [p for p in after["pairs"] if (p["left"], p["right"]) not in b_pairs],
            "removed": [p for p in before["pairs"] if (p["left"], p["right"]) not in a_pairs],
        },
    }


def handle_compare(store: ReaderStore, q: dict[str, str]) -> dict[str, Any]:
    left_id, left_end, right_id = q.get("id", ""), q.get("end"), q["other"]
    left_sel = handle_selection(store, left_id, left_end)
    right_sel = handle_selection(store, right_id, q.get("other_end"))

    l_rows, _ = _resolve_selection_rows(store, left_id, left_end)
    r_rows, _ = _resolve_selection_rows(store, right_id, q.get("other_end"))
    vecs = store.vectors_for_shas(
        [r["input_sha"] for r in l_rows + r_rows if r.get("input_sha")]
    )
    l_valid = [r for r in l_rows if r.get("input_sha") in vecs]
    r_valid = [r for r in r_rows if r.get("input_sha") in vecs]

    scores: dict[str, float | None] = {}
    pairs_out: list[dict[str, Any]] = []
    if l_valid and r_valid:
        a = np.stack([vecs[r["input_sha"]] for r in l_valid])
        b = np.stack([vecs[r["input_sha"]] for r in r_valid])
        mean_a = a.mean(axis=0) / max(float(np.linalg.norm(a.mean(axis=0))), 1e-12)
        mean_b = b.mean(axis=0) / max(float(np.linalg.norm(b.mean(axis=0))), 1e-12)
        scores, pair_idxs, mat = metrics(
            (a, mean_a, mean_a if len(a) == 1 else None),
            (b, mean_b, mean_b if len(b) == 1 else None),
        )
        pairs_out = [
            {"left": l_valid[i]["id"], "right": r_valid[j]["id"], "score": round(float(mat[i, j]), 4)}
            for i, j in pair_idxs
        ]

    # Fingerprint covers exact unit IDs, text hashes, and scores so an unchanged pair returns the same saved run.
    pair_key = f"{left_id}|{left_end or ''}|{right_id}"
    fp_payload = json.dumps(
        {
            "left": [(r["id"], r.get("input_sha")) for r in l_rows],
            "right": [(r["id"], r.get("input_sha")) for r in r_rows],
            "space": DEFAULT_SPACE,
        },
        sort_keys=True,
    )
    fingerprint = hashlib.sha256(fp_payload.encode("utf-8")).hexdigest()

    history = store.load_comparison_history(pair_key)
    changes = None
    if history and history[-1].get("fingerprint") == fingerprint:
        current = history[-1]
    else:
        current = {
            "run": (history[-1]["run"] + 1) if history else 1,
            "date": datetime.now(UTC).strftime("%Y-%m-%d"),
            "fingerprint": fingerprint,
            "scores": scores,
            "pairs": pairs_out,
            "unit_ids": {
                "left": [r["id"] for r in l_rows],
                "right": [r["id"] for r in r_rows],
            },
        }
        if history:
            changes = _compute_comparison_diff(history[-1], current)
        history.append(current)
        store.save_comparison_history(pair_key, history)

    run_summaries = [{"run": r["run"], "date": r["date"], "scores": r["scores"]} for r in history]
    return {
        "left": left_sel,
        "right": right_sel,
        "scores": current["scores"],
        "space": DEFAULT_SPACE,
        "pairs": current["pairs"],
        "run": run_summaries[-1],
        "history": run_summaries,
        "changes": changes,
    }


# --- New R1 Discovery endpoints ---


def handle_discoveries(store: ReaderStore, q: dict[str, str]) -> dict[str, Any]:
    snap = store.discoveries()
    split_f = q.get("split", "")
    track_f = q.get("track", "")
    lens_f = q.get("lens", "")
    trad_f = q.get("tradition", "")
    search_f = q.get("q", "").strip().lower()

    all_dossiers = snap.get("dossiers", [])
    traditions = sorted({d["left"]["tradition"] for d in all_dossiers} | {d["right"]["tradition"] for d in all_dossiers})

    items: list[dict[str, Any]] = []
    for d in all_dossiers:
        d_lens = d.get("lens") or ("plot" if str(d.get("track", "")).startswith("A_") else "moral")
        d_sublens = d.get("sublens") or d.get("track", "")
        if split_f and d["split"] != split_f:
            continue
        if track_f and d["track"] != track_f:
            continue
        if lens_f and lens_f not in (d_lens, d_sublens):
            continue
        if trad_f and trad_f not in (d["left"]["tradition"], d["right"]["tradition"]):
            continue
        cmp = d.get("comparison") or {}
        shared_concepts = cmp.get("shared_concepts") or []
        l_actors = [a.get("label") or a.get("name") or "" for a in (cmp.get("left_actors") or [])[:4]]
        r_actors = [a.get("label") or a.get("name") or "" for a in (cmp.get("right_actors") or [])[:4]]
        evidence = list(d.get("evidence") or [])
        syn = d.get("synopsis")
        if search_f:
            haystack = " ".join([
                d["left"]["work_title"],
                d["right"]["work_title"],
                d["left"]["tradition"],
                d["right"]["tradition"],
                d["left"]["span"],
                d["right"]["span"],
                (syn.get("headline", "") if isinstance(syn, dict) else ""),
                (syn.get("summary", "") if isinstance(syn, dict) else ""),
                (syn.get("why_matched", "") if isinstance(syn, dict) else ""),
                *shared_concepts,
                *l_actors,
                *r_actors,
                *evidence,
            ]).lower()
            if search_f not in haystack:
                continue
        items.append({
            "id": d["id"],
            "split": d["split"],
            "track": d["track"],
            "lens": d_lens,
            "sublens": d_sublens,
            "score": d["score"],
            "ratio": d.get("ratio"),
            "n_pairs": d.get("n_pairs"),
            "evidence": evidence[:5],
            "synopsis": syn if isinstance(syn, dict) else None,
            "left": {
                "work_key": d["left"]["work_key"],
                "work_title": d["left"]["work_title"],
                "tradition": d["left"]["tradition"],
                "edition_id": d["left"]["edition_id"],
                "span": format_ref_span(d["left"]["span"]),
                "mode": d["left"]["mode"],
                "actors": l_actors,
            },
            "right": {
                "work_key": d["right"]["work_key"],
                "work_title": d["right"]["work_title"],
                "tradition": d["right"]["tradition"],
                "edition_id": d["right"]["edition_id"],
                "span": format_ref_span(d["right"]["span"]),
                "mode": d["right"]["mode"],
                "actors": r_actors,
            },
            "shared_concepts": shared_concepts[:8],
            "left_preview": (d["left"]["units"][0]["text"][:140] if d["left"].get("units") else ""),
            "right_preview": (d["right"]["units"][0]["text"][:140] if d["right"].get("units") else ""),
        })

    return {
        "generated_at": snap.get("generated_at"),
        "pipeline": snap.get("pipeline"),
        "method_summary": snap.get("method_summary", ""),
        "counts": snap.get("counts", {}),
        "traditions": traditions,
        "items": items,
    }


def _clean_dossier_side(side: dict[str, Any]) -> dict[str, Any]:
    return {
        **side,
        "span": format_ref_span(side.get("span", "")),
        "units": [{**u, "ref": format_ref(u.get("ref", ""))} for u in side.get("units", [])],
    }


def handle_dossier(store: ReaderStore, q: dict[str, str]) -> dict[str, Any]:
    did = q.get("id", "")
    if not did:
        raise ValueError("Missing dossier id.")
    for d in store.discoveries().get("dossiers", []):
        if d["id"] == did:
            cmp = {
                "left_places_objects": [],
                "right_places_objects": [],
                **(d.get("comparison") or {}),
            }
            return {
                **d,
                "lens": d.get("lens") or ("plot" if str(d.get("track", "")).startswith("A_") else "moral"),
                "sublens": d.get("sublens") or d.get("track", ""),
                "evidence": list(d.get("evidence") or []),
                "synopsis": d.get("synopsis") if isinstance(d.get("synopsis"), dict) else None,
                "comparison": cmp,
                "left": _clean_dossier_side(d["left"]),
                "right": _clean_dossier_side(d["right"]),
                "aligned_pairs": [
                    {
                        **p,
                        "left_ref": format_ref(p.get("left_ref", "")),
                        "right_ref": format_ref(p.get("right_ref", "")),
                    }
                    for p in d.get("aligned_pairs", [])
                ],
            }
    raise KeyError(f"Unknown dossier: {did}")


def handle_archetypes(store: ReaderStore, q: dict[str, str]) -> dict[str, Any]:
    """Multi-tradition archetypes (>=3-6 independent traditions) from the R2 snapshot."""
    snap = store.discoveries()
    lens_f = q.get("lens", "")
    trad_f = q.get("tradition", "")
    search_f = q.get("q", "").strip().lower()

    raw = snap.get("archetypes", [])
    traditions = sorted({t for a in raw for t in a.get("traditions", [])})

    items: list[dict[str, Any]] = []
    for a in raw:
        if lens_f and a.get("lens") != lens_f:
            continue
        if trad_f and trad_f not in a.get("traditions", []):
            continue
        sig = a.get("signature") or {}
        members = [
            {**m, "ref_span": format_ref_span(m.get("ref_span", ""))}
            for m in a.get("members", [])
        ]
        if search_f:
            haystack = " ".join([
                a.get("display_title", ""),
                *a.get("traditions", []),
                *(m.get("work_title", "") for m in members),
                *(m.get("excerpt", "") for m in members),
                *(t for vals in sig.values() for t in vals),
                *(ag for m in members for ag in m.get("agents", [])),
                *(po for m in members for po in m.get("places_objects", [])),
            ]).lower()
            if search_f not in haystack:
                continue
        items.append({**a, "members": members})

    return {
        "generated_at": snap.get("generated_at"),
        "pipeline": snap.get("pipeline"),
        "counts": snap.get("counts", {}),
        "traditions": traditions,
        "items": items,
    }


def handle_traditions_map(store: ReaderStore) -> dict[str, Any]:
    """Cross-lens structural map across independent traditions derived from archetype profiles."""
    snap = store.discoveries()
    tmap = snap.get("tradition_map") or {"traditions": [], "lenses": {}, "cross_lens_divergences": []}
    return {
        "generated_at": snap.get("generated_at"),
        "pipeline": snap.get("pipeline"),
        "counts": snap.get("counts", {}),
        **tmap,
    }


def handle_stories(store: ReaderStore, q: dict[str, str]) -> dict[str, Any]:
    snap = store.discoveries()
    edition_f = q.get("edition", "")
    work_f = q.get("work", "")
    split_f = q.get("split", "")
    mode_f = q.get("mode", "")

    works_out = []
    for w in snap.get("works", []):
        if split_f and w["split"] != split_f:
            continue
        if work_f and w["work_key"] != work_f:
            continue
        if edition_f and edition_f not in w.get("edition_ids", []):
            continue
        stories = [
            {**st, "ref_span": format_ref_span(st.get("ref_span", ""))}
            for st in w.get("stories", [])
            if not mode_f or st["mode"] == mode_f
        ]
        resumptions = [
            {
                **r,
                "parts": [
                    {**p, "ref_span": format_ref_span(p.get("ref_span", ""))}
                    for p in r.get("parts", [])
                ],
            }
            for r in w.get("resumptions", [])
        ]
        works_out.append({
            **w,
            "stories": stories,
            "resumptions": resumptions,
            "story_count": len(stories),
        })

    return {
        "generated_at": snap.get("generated_at"),
        "works": works_out,
    }


def dispatch(store: ReaderStore, path: str, q: dict[str, str]) -> Any:
    """Dispatch one GET route and return a JSON-serializable payload."""
    key, end = q.get("id", ""), q.get("end")
    if path == "/api/health" or path == "/health":
        return {"status": "ok", "catalog": store.catalog}
    if path == "/api/catalog":
        return handle_catalog(store)
    if path == "/api/sections":
        return handle_sections(store, q)
    if path == "/api/units":
        return handle_units(store, q)
    if path == "/api/translations":
        return handle_translations(store, q)
    if path == "/api/search":
        return handle_search(store, q)
    if path == "/api/selection":
        return handle_selection(store, key, end)
    if path == "/api/inputs":
        return handle_inputs(store, key)
    if path == "/api/lineage":
        return handle_lineage(store, key)
    if path == "/api/graph":
        return handle_graph(store, key, max(0, int(q.get("offset", "0") or "0")))
    if path == "/api/matches":
        return handle_matches(store, q)
    if path == "/api/compare":
        return handle_compare(store, q)
    if path == "/api/discoveries":
        return handle_discoveries(store, q)
    if path == "/api/dossier":
        return handle_dossier(store, q)
    if path == "/api/archetypes":
        return handle_archetypes(store, q)
    if path == "/api/traditions-map":
        return handle_traditions_map(store)
    if path == "/api/stories":
        return handle_stories(store, q)
    # Research-table endpoints that stay empty until a formal MLflow release is published.
    if path in ("/api/compositions", "/api/participants", "/api/events"):
        return []
    raise KeyError(f"Unknown API route: {path}")
