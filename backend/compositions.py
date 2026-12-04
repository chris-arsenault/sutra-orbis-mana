"""Computed compositions, alignments and participants as the application serves them.

The served rows are those of the runs the discovery stages last materialized; experiment runs
stay in the research tables and are read through the harness.
"""

import json

SERVED = "SELECT run FROM materializations WHERE stage IN ('threads','compose','parallels','port')"
PARTICIPANTS = "SELECT run FROM materializations WHERE stage='entities'"


def locate(db, key):
    """(run, id, edition) of a served composition with this key."""
    row = db.execute(f"SELECT run,id,edition_id FROM compositions WHERE key=? AND run IN ({SERVED}) "
                     "ORDER BY run DESC LIMIT 1", (key,)).fetchone()
    if not row:
        raise KeyError(f"No computed composition {key}")
    return tuple(row)


def units(db, key):
    run, cid, _ = locate(db, key)
    return [dict(r) for r in db.execute("""SELECT u.* FROM composition_members m JOIN units u ON u.id=m.unit
        WHERE m.run=? AND m.composition=? ORDER BY m.pos""", (run, cid))]


def _summary(db, row):
    first, last = (db.execute("SELECT ref FROM units WHERE edition_id=? AND pos=?", (row["edition_id"], p)).fetchone()
                   for p in (row["first"], row["last"]))
    size = db.execute("SELECT count(*) FROM composition_members WHERE run=? AND composition=?",
                      (row["run"], row["id"])).fetchone()[0]
    return {"key": row["key"], "edition": row["edition_id"], "scale": row["scale"], "origins": json.loads(row["origins"]),
            "first_ref": first[0] if first else None, "last_ref": last[0] if last else None, "size": size,
            "discontinuous": row["gaps"] != "[]"}


def _keys(db, run, ids):
    return [r[0] for r in db.execute(
        f"SELECT key FROM compositions WHERE run=? AND id IN ({','.join('?' * len(ids))}) ORDER BY first,last DESC",
        (run, *ids))] if ids else []


def describe(db, key):
    """A composition with its evidence, gaps, containment and alignments."""
    run, cid, _ = locate(db, key)
    row = db.execute("SELECT * FROM compositions WHERE run=? AND id=?", (run, cid)).fetchone()
    parents = [r[0] for r in db.execute("SELECT parent FROM containment WHERE run=? AND child=?", (run, cid))]
    children = [r[0] for r in db.execute("SELECT child FROM containment WHERE run=? AND parent=?", (run, cid))]
    stage = db.execute("SELECT stage,scope FROM materializations WHERE run=?", (run,)).fetchone()
    return {**_summary(db, row), "evidence": json.loads(row["evidence"]), "gaps": json.loads(row["gaps"]),
            "parents": _keys(db, run, parents), "children": _keys(db, run, children),
            "stage": dict(stage) if stage else None, "run": run, "parallels": parallels(db, key)}


def containing(db, unit):
    """Served compositions that include a unit, smallest first."""
    rows = db.execute(f"""SELECT c.* FROM composition_members m
        JOIN compositions c ON c.run=m.run AND c.id=m.composition
        WHERE m.unit=? AND m.run IN ({SERVED}) ORDER BY c.last-c.first, c.first""", (unit,)).fetchall()
    seen, out = set(), []
    for row in rows:
        if row["key"] not in seen:
            seen.add(row["key"])
            out.append(_summary(db, row))
    return out


def parallels(db, key):
    """Alignments in served runs whose left or right side is this composition."""
    out = []
    for side, other in (("left", "right"), ("right", "left")):
        rows = db.execute(f"""SELECT a.*, o.key AS other FROM alignments a
            JOIN compositions s ON s.run=a.run AND s.id=a.{side}_composition
            JOIN compositions o ON o.run=a.run AND o.id=a.{other}_composition
            WHERE s.key=? AND a.run IN ({SERVED})""", (key,)).fetchall()
        for r in rows:
            evidence = json.loads(r["evidence"])
            out.append({"run": r["run"], "alignment": r["id"], "side": side, "other": r["other"],
                        "other_edition": r[f"{other}_edition"], "raw": r["raw"], "normalized": r["normalized"],
                        "coverage": [r["left_coverage"], r["right_coverage"]], "p": evidence.get("p"),
                        "discovery": evidence.get("discovery")})
    return sorted(out, key=lambda a: (not a["discovery"], -(a["normalized"] or 0)))


def alignment(db, run, aid):
    """An alignment's ordered pairs with their texts, its gaps and its scores."""
    row = db.execute("SELECT * FROM alignments WHERE run=? AND id=?", (run, aid)).fetchone()
    if not row:
        raise KeyError(f"No alignment {aid} in run {run}")
    pairs = [dict(r) for r in db.execute("""SELECT p.pos,p.score,l.id AS left_id,l.ref AS left_ref,l.text AS left_text,
        r.id AS right_id,r.ref AS right_ref,r.text AS right_text FROM alignment_pairs p
        JOIN units l ON l.id=p.left_unit JOIN units r ON r.id=p.right_unit
        WHERE p.run=? AND p.alignment=? ORDER BY p.pos""", (run, aid))]
    keys = {side: db.execute("SELECT key FROM compositions WHERE run=? AND id=?", (run, row[f"{side}_composition"])).fetchone()
            for side in ("left", "right")}
    return {"run": run, "alignment": aid, "left_edition": row["left_edition"], "right_edition": row["right_edition"],
            "left": keys["left"][0] if keys["left"] else None, "right": keys["right"][0] if keys["right"] else None,
            "raw": row["raw"], "normalized": row["normalized"], "coverage": [row["left_coverage"], row["right_coverage"]],
            "evidence": json.loads(row["evidence"]), "pairs": pairs}


def participants(db, unit):
    """Participant chains mentioned in a unit, from its own edition's extraction or, for an edition
    without one, from the units aligned with it in editions that have one."""
    from .graph import aligned_units

    edition = db.execute("SELECT edition_id FROM units WHERE id=?", (unit,)).fetchone()
    if not edition:
        raise KeyError(f"Unknown unit {unit}")
    sources = [(unit, None)]
    if not db.execute(f"SELECT 1 FROM mentions WHERE unit=? AND run IN ({PARTICIPANTS}) LIMIT 1", (unit,)).fetchone():
        extracted = [r[0] for r in db.execute(
            "SELECT scope FROM materializations WHERE stage='entities' AND scope!=?", (edition[0],))]
        sources = [(t, other) for other in extracted for t in aligned_units(db, edition[0], other).get(unit, ())]
    out = []
    for source, via in sources:
        rows = db.execute(f"""SELECT c.edition_id,c.id,c.label,c.type,c.mentions,c.units,
            group_concat(m.text, ' | ') AS here FROM mentions m
            JOIN chains c ON c.run=m.run AND c.edition_id=m.edition_id AND c.id=m.chain
            WHERE m.unit=? AND m.run IN ({PARTICIPANTS}) GROUP BY c.edition_id,c.id ORDER BY c.units DESC""",
                          (source,))
        out += [{**dict(r), "unit": source, "via": via} for r in rows]
    return out


def label(db, key):
    try:
        run, cid, edition = locate(db, key)
    except KeyError:
        return None
    row = db.execute("SELECT * FROM compositions WHERE run=? AND id=?", (run, cid)).fetchone()
    s = _summary(db, row)
    work = db.execute("SELECT work FROM editions WHERE id=?", (edition,)).fetchone()
    return f"{work[0] if work else edition} {s['first_ref']}–{s['last_ref']} · computed {s['scale']}"
