"""Reconcile the database with the source files, the pinned artifacts and the lineage records."""

import json
from collections import Counter
from itertools import groupby

from .corpus import ROOT, artifact_path, digest
from .embedding import active
from .pipeline import Build, native_rows
from .sources import EDITIONS, SOURCE_OF, SOURCES


def verify_library(db):
    problems = []
    space = db.execute("SELECT value FROM settings WHERE key='space'").fetchone()
    if not space:
        raise ValueError("The semantic index has not been built")
    indexed = {r[0] for r in db.execute("SELECT entity FROM inputs WHERE space=? AND part=0", (space[0],))}
    embedded = {r[0] for r in db.execute("SELECT scope FROM materializations WHERE stage='embed'")}
    awaiting = []
    languages = active().languages
    totals, families = Counter(), set()
    for e in sorted(EDITIONS.values(), key=lambda e: (e.tradition, e.work, e.id)):
        module = SOURCES[SOURCE_OF[e.id]]
        stored_edition = db.execute("SELECT digest FROM editions WHERE id=?", (e.id,)).fetchone()
        path = artifact_path(e.url)
        if not stored_edition or not path.exists():
            problems.append(f"{e.id}: not acquired")
            continue
        raw = path.read_bytes()
        if digest(raw) != stored_edition[0] or (e.sha256 and digest(raw) != e.sha256):
            problems.append(f"{e.id}: artifact bytes differ from the recorded or pinned digest")
            continue
        stored = [tuple(r) for r in db.execute(
            "SELECT section,ref,text FROM units WHERE edition_id=? ORDER BY pos", (e.id,))]
        rows = native_rows(e, raw)
        if [r[:3] for r in rows] != stored:
            problems.append(f"{e.id}: stored units differ from the current source file")
            continue
        located = dict(db.execute(
            "SELECT l.unit,l.details FROM locators l JOIN units u ON u.id=l.unit WHERE u.edition_id=?", (e.id,)))
        if located != {f"{e.id}/{r[1]}": json.dumps(r[3], ensure_ascii=False) for r in rows if r[3] is not None}:
            problems.append(f"{e.id}: locators differ from the current source file")
        expected = module.inventory(e, raw, stored)
        readable = sum(bool(t.strip()) for _, _, t in stored)
        inventory = db.execute(
            "SELECT records,readable,sections FROM source_inventory WHERE edition_id=?", (e.id,)).fetchone()
        if not inventory or tuple(inventory) != (expected, readable, len({s for s, _, _ in stored})):
            problems.append(f"{e.id}: catalog inventory differs from its local source")
        if readable or (getattr(module, "FACSIMILE", False) and stored):
            families.add((e.tradition, e.family))
        if e.language in languages and e.id not in embedded:
            awaiting.append(e.id)
        elif e.language in languages:
            for _, ref, text in stored:
                if (f"{e.id}/{ref}" in indexed) != bool(text.strip()):
                    problems.append(f"{e.id}/{ref}: semantic index disagrees with source coverage")
                    break
        print(f"{e.tradition} | {e.work} | {e.edition} | {readable}/{expected} readable")
        totals[e.tradition] += readable
    roster = json.loads((ROOT / "docs/corpus/traditions.dataset.json").read_text())["items"]
    missing = {(r["Tradition"], f) for r in roster for f in r["Corpus candidates"]} - families
    if missing:
        problems.append(f"Missing source families: {sorted(missing)}")
    # Windows hold consecutive native units of one section.
    for span, members in groupby(db.execute(
        """SELECT m.span,u.pos,u.section FROM members m JOIN spans s ON s.id=m.span
        JOIN units u ON u.id=m.unit WHERE s.kind='window' ORDER BY m.span,m.pos"""), key=lambda r: r[0]):
        members = list(members)
        if any(b[1] != a[1] + 1 or b[2] != a[2] for a, b in zip(members, members[1:])):
            problems.append(f"{span}: window skips native units or crosses a section")
    if db.execute("SELECT count(*) FROM units").fetchone()[0] != db.execute(
        "SELECT count(*) FROM edges WHERE kind='contains'").fetchone()[0]:
        problems.append("The containment graph does not cover the acquired native records")
    for table in ("editions", "units", "spans", "inputs", "edges"):
        if db.execute(f"SELECT 1 FROM {table} WHERE run IS NULL LIMIT 1").fetchone():
            problems.append(f"{table} has rows without a producing run")
    # Edge endpoints are units, spans, edition/<id>, work/<name> or served computed compositions.
    nodes = {r[0] for r in db.execute("SELECT id FROM units UNION ALL SELECT id FROM spans")}
    nodes |= {f"edition/{r[0]}" for r in db.execute("SELECT id FROM editions")}
    nodes |= {f"work/{r[0]}" for r in db.execute("SELECT DISTINCT work FROM editions")}
    nodes |= {r[0] for r in db.execute(
        "SELECT key FROM compositions WHERE run IN (SELECT run FROM materializations WHERE stage IN ('compose','parallels'))")}
    # Research outputs belong to finished runs; a failed or interrupted run keeps none.
    for table in ("compositions", "alignments", "candidates"):
        if db.execute(f"SELECT 1 FROM {table} WHERE run NOT IN (SELECT id FROM runs WHERE output IS NOT NULL) LIMIT 1").fetchone():
            problems.append(f"{table} has rows of a run that did not finish")
    dangling = [
        f"{src} → {dst} ({stage} {scope})"
        for src, dst, stage, scope in db.execute("SELECT src,dst,stage,scope FROM edges")
        if not (src in nodes and dst in nodes)
    ]
    if dangling:
        problems.append(f"{len(dangling)} edges name a missing node, e.g. {dangling[0]}")
    for failure in db.execute("SELECT edition_id,error FROM attempts"):
        problems.append(f"{failure[0]}: acquisition failed ({failure[1]})")
    stale = Build(db, dry_run=True, log=lambda _: None).execute().plan
    # Editions never embedded, and the corpus stages over them, wait for embedding to be run.
    pending = [
        p for p in stale
        if (p[0] == "embed" and p[1] in awaiting and p[2] == "never built")
        or (awaiting and p[0] in ("index", "neighbors") and p[2] == "upstream will rerun")
    ]
    # Discovery stages that have never run wait for their methods to be released for the corpus;
    # once built, a stale discovery stage is a problem like any other.
    discovery = [p for p in stale if p[0] in ("compose", "parallels")
                 and (p[2] == "never built" or (p[0] == "parallels" and p[1] == "pairs"
                                               and not db.execute("SELECT 1 FROM materializations WHERE stage='parallels'").fetchone()))]
    pending += discovery
    problems += [f"stale {stage} {scope}: {reason}" for stage, scope, reason in stale if (stage, scope, reason) not in pending]
    print(f"{sum(totals.values()):,} readable native records across {len(totals)} traditions")
    if awaiting:
        print(f"{len(awaiting)} editions in {active().name}'s languages await embedding; their index coverage is not checked")
    if discovery:
        print(f"{len(discovery)} discovery stages (compose, parallels) have never run on this corpus")
    if problems:
        print(f"{len(problems)} problems:")
        for p in problems[:200]:
            print("  " + p)
        raise SystemExit(1)
