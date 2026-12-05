"""Saved, dated comparisons.

A comparison is a run of stage `compare`, scoped to the pair it compares. Its fingerprint covers
both sides' member units and texts, their embedding inputs and the active space, so rerunning an unchanged pair returns the saved result and a changed pair records a
new run that can be diffed against the earlier one."""

import json
from datetime import datetime, timezone

from .corpus import digest
from .research import compare


def scope(key, end, other):
    return f"{key}{' – ' + end if end and end != key else ''} | {other}"


def side(db, space, selection):
    """What one side of a comparison was computed from: content for the fingerprint, runs for lineage."""
    units = selection["units"]
    ids = [u["id"] for u in units]
    entities = ids + ([selection["id"]] if selection["span"] else [])
    marks = ",".join("?" * len(entities))
    inputs = db.execute(
        f"SELECT entity,part,digest,run FROM inputs WHERE space=? AND entity IN ({marks}) ORDER BY entity,part",
        [space, *entities],
    ).fetchall()
    content = {
        "id": selection["id"],
        "edition": selection["edition"]["id"],
        "units": ids,
        "text": digest("\n".join(u["text"] for u in units).encode()),
        "inputs": [r[:3] for r in inputs],
    }
    lineage = {
        "extract run": selection["edition"]["run"],
        "span run": selection["span"]["run"] if selection["span"] else None,
        "embed runs": sorted({r[3] for r in inputs}),
    }
    return content, lineage


def history(db, key, end, other):
    rows = db.execute(
        """SELECT r.id,r.started,r.fingerprint,c.scores FROM runs r JOIN comparisons c ON c.run=r.id
        WHERE r.stage='compare' AND r.scope=? ORDER BY r.id DESC""",
        (scope(key, end, other),),
    ).fetchall()
    return [{"run": r[0], "date": r[1], "fingerprint": r[2], "scores": json.loads(r[3])} for r in rows]


def saved_compare(db, index, key, end, other):
    """Compare a pair, reusing the latest saved run when nothing it depends on has changed."""
    result = compare(db, index, key, end, other)
    (left, left_runs), (right, right_runs) = (side(db, index.space, result[k]) for k in ("left", "right"))
    inputs = {"left": left, "right": right}
    params = {"space": json.loads(index.space), "methods": sorted(result["scores"])}
    fingerprint = digest(json.dumps([params, inputs], sort_keys=True, default=list).encode())
    runs = history(db, key, end, other)
    if not runs or runs[0]["fingerprint"] != fingerprint:
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        output = digest(json.dumps([result["scores"], result["pairs"]], sort_keys=True).encode())
        with db:
            run = db.execute(
                """INSERT INTO runs(stage,scope,fingerprint,output,params,inputs,stats,started,finished)
                VALUES('compare',?,?,?,?,?,?,?,?)""",
                (scope(key, end, other), fingerprint, output, json.dumps(params), json.dumps(inputs, default=list),
                 json.dumps({"pairs": len(result["pairs"])}), now, now),
            ).lastrowid
            db.execute(
                "INSERT INTO comparisons VALUES(?,?,?,?,?,?,?)",
                (run, key, end, other, json.dumps(result["scores"]), json.dumps(result["pairs"]),
                 json.dumps({"left": left["units"], "right": right["units"],
                             "left lineage": left_runs, "right lineage": right_runs})),
            )
        runs = history(db, key, end, other)
    result["run"] = runs[0]
    result["history"] = runs
    result["changes"] = diff(db, runs[1]["run"], runs[0]["run"]) if len(runs) > 1 else None
    return result


def diff(db, before, after):
    """Score, boundary and evidence changes between two saved runs of a comparison."""
    rows = {
        r[0]: (json.loads(r[1]), json.loads(r[2]), json.loads(r[3]), r[4])
        for r in db.execute(
            """SELECT c.run,c.scores,c.pairs,c.members,r.started FROM comparisons c JOIN runs r ON r.id=c.run
            WHERE c.run IN (?,?)""",
            (before, after),
        )
    }
    if before not in rows or after not in rows:
        raise KeyError("Choose two saved comparison runs")
    (s0, p0, m0, d0), (s1, p1, m1, d1) = rows[before], rows[after]
    pairs0 = {(p["left"], p["right"]): p["score"] for p in p0}
    pairs1 = {(p["left"], p["right"]): p["score"] for p in p1}
    return {
        "before": {"run": before, "date": d0, "lineage": {k: m0[k] for k in ("left lineage", "right lineage")}},
        "after": {"run": after, "date": d1, "lineage": {k: m1[k] for k in ("left lineage", "right lineage")}},
        "scores": {
            k: {"before": s0.get(k), "after": s1.get(k)}
            for k in sorted(set(s0) | set(s1))
            if s0.get(k) != s1.get(k)
        },
        "units": {
            side: {
                "added": [u for u in m1[side] if u not in m0[side]],
                "removed": [u for u in m0[side] if u not in m1[side]],
            }
            for side in ("left", "right")
        },
        "pairs": {
            "added": [{"left": a, "right": b, "score": s} for (a, b), s in pairs1.items() if (a, b) not in pairs0],
            "removed": [{"left": a, "right": b, "score": s} for (a, b), s in pairs0.items() if (a, b) not in pairs1],
        },
    }
