"""Run-scoped research outputs and the data contract they follow.

Compositions are spans of one edition's units in source order; a span that skips units with text
states evidence for each gap; containment is strict, so hierarchies are acyclic, and a composition
may belong to several. Alignments pair units of two editions in order on both sides. Candidates
are ranked retrieval results with every score that produced the rank. Participants are chains of
mentions, each mention a character range of one unit's native text or of its translation, within
one edition. Events are predicates with their arguments, each a character range of one unit (or
its translation), arguments linked to the edition's chains and events linked to the events that
govern their clauses. Narrative statistics are counts of protagonist slots and slot pairs; schemas
are chains of slots induced from them. Analyses are computed structures over a subject (a
composition key or two joined by '~'), such as an event alignment and its differences, whose
citations name events. Translations give one text per unit with text. Judgments name their
subject, verdict, rationale, evidence and source. Every row names its run.

RunRecorder checks every output and keeps the rows in memory, as dicts by column; the Databricks
experiment and evaluate jobs (sutra/research_run.py) write them once the run succeeds. Recorder is
its adapter for the local SQLite pipeline, which writes each row as it is recorded.
"""

import bisect
import hashlib
import json
from datetime import UTC, datetime
from itertools import pairwise

# The rows each run owns, in a stable column order without the run itself.
OUTPUTS = {
    "compositions": "id,edition_id,scale,first,last,origins,gaps,evidence",
    "composition_members": "composition,pos,unit",
    "containment": "parent,child",
    "alignments": "id,left_edition,right_edition,left_composition,right_composition,raw,normalized,"
                  "left_coverage,right_coverage,evidence",
    "alignment_pairs": "alignment,pos,left_unit,right_unit,score",
    "candidates": "query,ranking,rank,target,scores",
    "chains": "edition_id,id,label,type,mentions,units,evidence",
    "mentions": "edition_id,unit,start,stop,chain,text,type,layer",
    "events": "edition_id,id,unit,start,stop,lemma,text,layer,features,args,links",
    "event_slots": "lemma,role,count",
    "event_pairs": "a_lemma,a_role,b_lemma,b_role,count,before",
    "schemas": "id,slots,score,evidence",
    "translations": "edition_id,unit,text",
    "analyses": "subject,task,output",
    "judgments": "subject,verdict,rationale,evidence,source",
}
# Columns of the recorded rows: the outputs, plus each composition's stable key.
COLUMNS = {t: tuple(c.split(",")) + (("key",) if t == "compositions" else ()) for t, c in OUTPUTS.items()}


class ContractError(ValueError):
    pass


def composition_key(edition, units):
    """A stable id for a membership, the same in every run that records it."""
    return f"composition/{edition}/{hashlib.sha256(chr(10).join(units).encode()).hexdigest()[:16]}"


class MemoryUnits:
    """The units a run may cite, from rows of id, edition_id, pos and text."""

    def __init__(self, rows):
        self._units = {r["id"]: (r["edition_id"], r["pos"], r["text"]) for r in rows}
        self._positions = {}
        for edition, pos, text in self._units.values():
            if text.strip():
                self._positions.setdefault(edition, []).append(pos)
        for positions in self._positions.values():
            positions.sort()

    def locate(self, unit):
        found = self._units.get(unit)
        return found[:2] if found else None

    def text(self, unit):
        return self._units[unit][2]

    def text_positions(self, edition):
        return self._positions.get(edition, [])


class SQLiteUnits:
    """The units of the local SQLite database."""

    def __init__(self, db):
        self._db = db

    def locate(self, unit):
        row = self._db.execute("SELECT edition_id,pos FROM units WHERE id=?", (unit,)).fetchone()
        return (row[0], row[1]) if row else None

    def text(self, unit):
        return self._db.execute("SELECT text FROM units WHERE id=?", (unit,)).fetchone()[0]

    def text_positions(self, edition):
        return [r[0] for r in self._db.execute(
            "SELECT pos FROM units WHERE edition_id=? AND trim(text)!='' ORDER BY pos", (edition,))]


class RunRecorder:
    """Checks one run's outputs against the contract and keeps their rows in memory."""

    def __init__(self, units, run=None):
        self._lookup, self.run = units, run
        self.rows = {t: [] for t in OUTPUTS}
        self._metrics, self._next = {}, {"compositions": 0, "alignments": 0}
        self._memberships, self._members, self._units, self._texts = {}, {}, {}, {}
        self._contains, self._keys, self._compositions, self._chains = set(), {}, {}, {}

    # Storage hooks: the SQLite adapter overrides them to write as it records.
    def _insert(self, table, rows):
        self.rows[table].extend(rows)

    def _update_composition(self, cid, origins, evidence):
        self._compositions[cid].update(origins=origins, evidence=evidence)

    def _composition_sources(self, cid):
        row = self._compositions[cid]
        return row["origins"], row["evidence"]

    def _recorded_chains(self, edition):
        return self._chains.get(edition, set())

    def _edition(self, edition):
        """Hook for readers that limit which editions may be recorded."""

    def _locate(self, unit):
        if unit not in self._units:
            found = self._lookup.locate(unit)
            if not found:
                raise ContractError(f"Unknown unit {unit}")
            self._units[unit] = tuple(found)
        return self._units[unit]

    def _skipped(self, edition, a, b):
        """Units with text strictly between positions a and b. Blank units are not gaps."""
        if edition not in self._texts:
            self._texts[edition] = list(self._lookup.text_positions(edition))
        positions = self._texts[edition]
        return bisect.bisect_left(positions, b) - bisect.bisect_right(positions, a)

    def metric(self, name, value):
        self._metrics[name] = json.loads(json.dumps(value))

    def composition(self, edition, units, origin, scale=None, children=(), gap_evidence=(), evidence=None):
        """Record a span of one edition's units in source order and return its id.

        A span that skips units with text states evidence for each such gap, in order. Children
        are compositions it strictly contains. Recording the same membership again adds the
        origin and its evidence to the existing composition."""
        self._edition(edition)
        units = list(units)
        if not units:
            raise ContractError("A composition has members")
        located = [self._locate(u) for u in units]
        if any(e != edition for e, _ in located):
            raise ContractError(f"A composition holds units of {edition} only")
        positions = [p for _, p in located]
        if any(b <= a for a, b in pairwise(positions)):
            raise ContractError("Composition members are distinct and in source order")
        gaps = [(i, n) for i, (a, b) in enumerate(pairwise(positions))
                if (n := self._skipped(edition, a, b))]
        if len(gap_evidence) != len(gaps):
            raise ContractError(
                f"This composition skips text at {len(gaps)} places and states evidence for {len(gap_evidence)}")
        membership = (edition, tuple(units))
        if membership in self._memberships:
            cid = self._merge(self._memberships[membership], origin, evidence)
        else:
            self._next["compositions"] += 1
            cid = self._next["compositions"]
            key = composition_key(edition, units)
            gap_rows = [{"after": units[i], "before": units[i + 1], "omitted": n, "evidence": ev}
                        for (i, n), ev in zip(gaps, gap_evidence)]
            row = {"id": cid, "edition_id": edition, "scale": None if scale is None else str(scale),
                   "first": positions[0], "last": positions[-1], "origins": json.dumps([origin]),
                   "gaps": json.dumps(gap_rows, ensure_ascii=False),
                   "evidence": json.dumps({origin: evidence}, ensure_ascii=False), "key": key}
            self._compositions[cid] = row
            self._insert("compositions", [row])
            self._insert("composition_members",
                         [{"composition": cid, "pos": i, "unit": u} for i, u in enumerate(units)])
            self._memberships[membership] = cid
            self._members[cid] = (edition, frozenset(units))
            self._keys[cid] = key
        for child in children:
            self.contain(cid, child)
        return cid

    def contain(self, parent, child):
        """Record that a composition strictly contains another of the same edition."""
        for cid in (parent, child):
            if cid not in self._members:
                raise ContractError(f"Composition {cid} is not in this run")
        if self._members[parent][0] != self._members[child][0]:
            raise ContractError("Containment stays within one edition")
        if not self._members[child][1] < self._members[parent][1]:
            raise ContractError("A parent strictly contains its child")
        if (parent, child) not in self._contains:
            self._contains.add((parent, child))
            self._insert("containment", [{"parent": parent, "child": child}])

    def _merge(self, cid, origin, evidence):
        origins, recorded = (json.loads(v) for v in self._composition_sources(cid))
        if origin not in origins:
            origins.append(origin)
            recorded[origin] = evidence
            self._update_composition(cid, json.dumps(origins), json.dumps(recorded, ensure_ascii=False))
        return cid

    def alignment(self, pairs, raw=None, normalized=None, left_coverage=None, right_coverage=None,
                  left_composition=None, right_composition=None, evidence=None):
        """Record an ordered alignment between two editions as (left unit, right unit, score)
        pairs and return its id. Both sides advance in source order; a unit may pair with several
        on the other side, but pairs never cross or repeat. Raw, normalized and coverage scores
        stay separate."""
        pairs = list(pairs)
        if not pairs:
            raise ContractError("An alignment has pairs")
        left = [self._locate(a) for a, _, _ in pairs]
        right = [self._locate(b) for _, b, _ in pairs]
        sides = {e for e, _ in left}, {e for e, _ in right}
        if len(sides[0]) != 1 or len(sides[1]) != 1:
            raise ContractError("Each side of an alignment is one edition")
        left_edition, right_edition = sides[0].pop(), sides[1].pop()
        self._edition(left_edition)
        self._edition(right_edition)
        if left_edition == right_edition:
            raise ContractError("An alignment joins two editions; within one edition, record a composition")
        steps = zip([p for _, p in left], [p for _, p in right], [p for _, p in left[1:]], [p for _, p in right[1:]])
        if any(l2 < l1 or r2 < r1 or (l1, r1) == (l2, r2) for l1, r1, l2, r2 in steps):
            raise ContractError("Alignment pairs advance in source order on both sides without crossing or repeating")
        for cid, edition in ((left_composition, left_edition), (right_composition, right_edition)):
            if cid is not None and (cid not in self._members or self._members[cid][0] != edition):
                raise ContractError(f"Composition {cid} is not in this run and edition {edition}")
        self._next["alignments"] += 1
        aid = self._next["alignments"]
        self._insert("alignments", [{
            "id": aid, "left_edition": left_edition, "right_edition": right_edition,
            "left_composition": left_composition, "right_composition": right_composition, "raw": raw,
            "normalized": normalized, "left_coverage": left_coverage, "right_coverage": right_coverage,
            "evidence": json.dumps(evidence, ensure_ascii=False)}])
        self._insert("alignment_pairs", [{"alignment": aid, "pos": i, "left_unit": a, "right_unit": b, "score": s}
                                         for i, (a, b, s) in enumerate(pairs)])
        return aid

    def candidate(self, query, rank, target, scores, ranking=""):
        """Record one ranked retrieval result: query and target are unit, span or composition keys;
        scores holds every score that produced the rank; ranking names the list when a query has
        several (one per target edition or per view)."""
        if not isinstance(rank, int) or rank < 1:
            raise ContractError("Ranks start at 1")
        self._insert("candidates", [{"query": query, "ranking": ranking, "rank": rank, "target": target,
                                     "scores": json.dumps(scores, sort_keys=True)}])

    def key(self, cid):
        """The stable key of a composition recorded in this run."""
        return self._keys[cid]

    def translations(self, edition, rows):
        """Record a translation of an edition as (unit, text) for units of that edition."""
        self._edition(edition)
        seen = set()
        for unit, text in rows:
            if self._locate(unit)[0] != edition:
                raise ContractError(f"Translated unit {unit} is not in {edition}")
            if unit in seen or not text.strip():
                raise ContractError(f"Unit {unit} needs exactly one non-empty translation")
            seen.add(unit)
        self._insert("translations", [{"edition_id": edition, "unit": u, "text": t} for u, t in rows])

    def analysis(self, subject, task, output):
        """Record a computed analysis of a subject: a composition key, or two joined by '~'."""
        self._insert("analyses", [{"subject": subject, "task": task,
                                   "output": json.dumps(output, ensure_ascii=False, sort_keys=True)}])

    def judgment(self, subject, verdict, rationale, evidence, source):
        """Record an evaluation-only judgment: what was judged, the verdict, why, the cited source
        evidence and who or what judged it (agent source review, a named scholarly source, an
        evaluation run)."""
        if not all(str(v).strip() for v in (subject, verdict, rationale, source)) or not evidence:
            raise ContractError("A judgment names its subject, verdict, rationale, evidence and source")
        self._insert("judgments", [{"subject": subject, "verdict": verdict, "rationale": rationale,
                                    "evidence": json.dumps(evidence, ensure_ascii=False), "source": source}])

    def narrative(self, slots, pairs, schemas):
        """Record narrative statistics and induced schemas (discovery/narrative.py): slots as
        (lemma, role, count), pairs as (a lemma, a role, b lemma, b role, count, times a came
        first) with a before b in sorted order, schemas as dicts of id, slots, score, evidence.
        Every slot a pair or schema names is counted."""
        counted = {(lemma, role) for lemma, role, _ in slots}
        if any(c < 1 for *_, c in slots):
            raise ContractError("Slot counts are positive")
        for a_lemma, a_role, b_lemma, b_role, count, before in pairs:
            if (a_lemma, a_role) not in counted or (b_lemma, b_role) not in counted:
                raise ContractError("A pair names counted slots")
            if not (a_lemma, a_role) < (b_lemma, b_role) or not 0 <= before <= count or count < 1:
                raise ContractError("A pair is ordered, counted, and its first-slot count is within its count")
        for s in schemas:
            if any(tuple(slot) not in counted for slot in s["slots"]):
                raise ContractError(f"Schema {s['id']} names an uncounted slot")
        self._insert("event_slots", [dict(zip(COLUMNS["event_slots"], row)) for row in slots])
        self._insert("event_pairs", [dict(zip(COLUMNS["event_pairs"], row)) for row in pairs])
        self._insert("schemas", [{"id": s["id"], "slots": json.dumps(s["slots"]), "score": s["score"],
                                  "evidence": json.dumps(s.get("evidence") or {})} for s in schemas])

    def _reader(self, texts):
        """Text of a unit in the recorded layer: native, or its translation when `texts` is given."""
        def read(unit):
            return texts.get(unit, "") if texts is not None else self._lookup.text(unit)
        return read

    def events(self, edition, events, texts=None):
        """Record an edition's events (entities.read): dicts of id, unit, start, stop, lemma, text,
        features, args and links. The predicate and every argument are exactly the characters
        [start, stop) of a unit of this edition's native text or, with `texts`, its translation;
        an argument's chain is one of the edition's chains recorded in this run; a link names
        another event of the edition. Ids increase in text order."""
        self._edition(edition)
        layer = "translation" if texts is not None else "native"
        chains = self._recorded_chains(edition)
        ids = [e["id"] for e in events]
        if ids != sorted(set(ids)):
            raise ContractError("Event ids are unique and increase in text order")
        known, read, source = set(ids), {}, self._reader(texts)

        def check(unit, start, stop, text, what):
            if self._locate(unit)[0] != edition:
                raise ContractError(f"{what} unit {unit} is not in {edition}")
            if unit not in read:
                read[unit] = source(unit)
            if not 0 <= start < stop <= len(read[unit]) or read[unit][start:stop] != text:
                raise ContractError(f"{what} {text!r} is not characters {start}:{stop} of {unit} ({layer})")

        rows = []
        for e in events:
            check(e["unit"], e["start"], e["stop"], e["text"], "Predicate")
            for a in e["args"]:
                check(a["unit"], a["start"], a["stop"], a["text"], "Argument")
                if a["chain"] is not None and a["chain"] not in chains:
                    raise ContractError(f"Argument names unknown chain {a['chain']}")
            if any(link["to"] not in known or link["to"] == e["id"] for link in e["links"]):
                raise ContractError(f"Event {e['id']} links to an unknown event")
            rows.append({"edition_id": edition, "id": e["id"], "unit": e["unit"], "start": e["start"],
                         "stop": e["stop"], "lemma": e["lemma"], "text": e["text"], "layer": layer,
                         "features": json.dumps(e["features"], sort_keys=True),
                         "args": json.dumps(e["args"], ensure_ascii=False),
                         "links": json.dumps(e["links"], ensure_ascii=False)})
        self._insert("events", rows)

    def participants(self, edition, chains, mentions, texts=None):
        """Record an edition's participant chains and their mentions.

        chains: dicts with id, label, type (or None) and evidence; mentions: (unit, start, stop,
        chain id, text, type) where text is exactly the characters [start, stop) of the unit's
        native text or, when `texts` maps units to their translation, of that translation. Every
        chain has a mention; mention and unit counts are derived here."""
        self._edition(edition)
        layer = "translation" if texts is not None else "native"
        ids = [c["id"] for c in chains]
        if len(set(ids)) != len(ids):
            raise ContractError("Chain ids are unique within an edition")
        read, seen, source = {}, {i: set() for i in ids}, self._reader(texts)
        counts = dict.fromkeys(ids, 0)
        rows = []
        for unit, start, stop, chain, text, kind in mentions:
            if self._locate(unit)[0] != edition:
                raise ContractError(f"Mention unit {unit} is not in {edition}")
            if chain not in counts:
                raise ContractError(f"Mention names unknown chain {chain}")
            if unit not in read:
                read[unit] = source(unit)
            if not 0 <= start < stop <= len(read[unit]) or read[unit][start:stop] != text:
                raise ContractError(f"Mention {text!r} is not characters {start}:{stop} of {unit} ({layer})")
            counts[chain] += 1
            seen[chain].add(unit)
            rows.append({"edition_id": edition, "unit": unit, "start": start, "stop": stop, "chain": chain,
                         "text": text, "type": kind, "layer": layer})
        if empty := [i for i, n in counts.items() if not n]:
            raise ContractError(f"Chains without mentions: {empty[:5]}")
        self._insert("chains", [{"edition_id": edition, "id": c["id"], "label": c["label"], "type": c.get("type"),
                                 "mentions": counts[c["id"]], "units": len(seen[c["id"]]),
                                 "evidence": json.dumps(c.get("evidence") or {}, ensure_ascii=False)}
                                for c in chains])
        self._chains.setdefault(edition, set()).update(ids)
        self._insert("mentions", rows)


def check_parse(edition, units, chains, mentions, events, texts=None):
    """Raise ContractError unless one edition's extracted participants and events (entities.read)
    meet the contract that RunRecorder.participants and RunRecorder.events enforce. units are the
    edition's unit rows (id, pos, text, ...) in source order; texts maps units to their translation
    when the parse read the translation layer."""
    recorder = RunRecorder(MemoryUnits([{**u, "edition_id": edition} for u in units]))
    recorder.participants(edition, chains, mentions, texts=texts)
    recorder.events(edition, events, texts=texts)


def outputs(db, run):
    return {t: [tuple(r) for r in db.execute(f"SELECT {columns} FROM {t} WHERE run=? ORDER BY rowid", (run,))]
            for t, columns in OUTPUTS.items()}


def discard(db, run):
    for table in OUTPUTS:
        db.execute(f"DELETE FROM {table} WHERE run=?", (run,))


class Recorder(RunRecorder):
    """The local SQLite pipeline's recorder: each checked row is written to the database under
    the run as it is recorded."""

    def __init__(self, db, run):
        super().__init__(SQLiteUnits(db), run)
        self._db = db

    def _insert(self, table, rows):
        columns = COLUMNS[table] + (("at",) if table == "judgments" else ())
        sql = f"INSERT INTO {table}(run,{','.join(columns)}) VALUES({','.join('?' * (len(columns) + 1))})"
        at = datetime.now(UTC).isoformat(timespec="seconds")
        self._db.executemany(sql, ((self.run, *(at if c == "at" else r[c] for c in columns)) for r in rows))

    def _update_composition(self, cid, origins, evidence):
        self._db.execute("UPDATE compositions SET origins=?,evidence=? WHERE run=? AND id=?",
                         (origins, evidence, self.run, cid))

    def _composition_sources(self, cid):
        return self._db.execute("SELECT origins,evidence FROM compositions WHERE run=? AND id=?",
                                (self.run, cid)).fetchone()

    def _recorded_chains(self, edition):
        return {r[0] for r in self._db.execute("SELECT id FROM chains WHERE run=? AND edition_id=?",
                                                (self.run, edition))}
