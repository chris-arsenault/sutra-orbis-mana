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
citations name events. Translations give one text per unit with text. Every row names its run.
Experiments (backend/harness.py) and the compose and parallels build stages write through this
recorder, so both follow the same contract.
"""

import bisect
import hashlib
import json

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


class ContractError(ValueError):
    pass


def composition_key(edition, units):
    """A stable id for a membership, the same in every run that records it."""
    return f"composition/{edition}/{hashlib.sha256(chr(10).join(units).encode()).hexdigest()[:16]}"


def outputs(db, run):
    return {t: [tuple(r) for r in db.execute(f"SELECT {columns} FROM {t} WHERE run=? ORDER BY rowid", (run,))]
            for t, columns in OUTPUTS.items()}


def discard(db, run):
    for table in OUTPUTS:
        db.execute(f"DELETE FROM {table} WHERE run=?", (run,))


class Recorder:
    """Writes one run's compositions, containment, alignments and candidates."""

    def __init__(self, db, run):
        self._db, self.run = db, run
        self._metrics, self._next = {}, {"compositions": 0, "alignments": 0}
        self._memberships, self._members, self._units, self._texts = {}, {}, {}, {}
        self._contains, self._keys = set(), {}

    def _edition(self, edition):
        """Hook for readers that limit which editions may be recorded."""

    def _locate(self, unit):
        if unit not in self._units:
            row = self._db.execute("SELECT edition_id,pos FROM units WHERE id=?", (unit,)).fetchone()
            if not row:
                raise ContractError(f"Unknown unit {unit}")
            self._units[unit] = (row[0], row[1])
        return self._units[unit]

    def _skipped(self, edition, a, b):
        """Units with text strictly between positions a and b. Blank units are not gaps."""
        if edition not in self._texts:
            self._texts[edition] = [r[0] for r in self._db.execute(
                "SELECT pos FROM units WHERE edition_id=? AND trim(text)!='' ORDER BY pos", (edition,))]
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
        if any(b <= a for a, b in zip(positions, positions[1:])):
            raise ContractError("Composition members are distinct and in source order")
        gaps = [(i, n) for i, (a, b) in enumerate(zip(positions, positions[1:]))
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
            self._db.execute(
                "INSERT INTO compositions(run,id,edition_id,scale,first,last,origins,gaps,evidence,key) "
                "VALUES(?,?,?,?,?,?,?,?,?,?)",
                (self.run, cid, edition, None if scale is None else str(scale), positions[0], positions[-1],
                 json.dumps([origin]), json.dumps(gap_rows, ensure_ascii=False),
                 json.dumps({origin: evidence}, ensure_ascii=False), key),
            )
            self._db.executemany("INSERT INTO composition_members VALUES(?,?,?,?)",
                                 ((self.run, cid, i, u) for i, u in enumerate(units)))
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
            self._db.execute("INSERT INTO containment VALUES(?,?,?)", (self.run, parent, child))

    def _merge(self, cid, origin, evidence):
        origins, recorded = self._db.execute(
            "SELECT origins,evidence FROM compositions WHERE run=? AND id=?", (self.run, cid)).fetchone()
        origins, recorded = json.loads(origins), json.loads(recorded)
        if origin not in origins:
            origins.append(origin)
            recorded[origin] = evidence
            self._db.execute("UPDATE compositions SET origins=?,evidence=? WHERE run=? AND id=?",
                             (json.dumps(origins), json.dumps(recorded, ensure_ascii=False), self.run, cid))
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
        self._db.execute(
            "INSERT INTO alignments VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (self.run, aid, left_edition, right_edition, left_composition, right_composition, raw, normalized,
             left_coverage, right_coverage, json.dumps(evidence, ensure_ascii=False)),
        )
        self._db.executemany("INSERT INTO alignment_pairs VALUES(?,?,?,?,?,?)",
                             ((self.run, aid, i, a, b, s) for i, (a, b, s) in enumerate(pairs)))
        return aid

    def candidate(self, query, rank, target, scores, ranking=""):
        """Record one ranked retrieval result: query and target are unit, span or composition keys;
        scores holds every score that produced the rank; ranking names the list when a query has
        several (one per target edition or per view)."""
        if not isinstance(rank, int) or rank < 1:
            raise ContractError("Ranks start at 1")
        self._db.execute("INSERT INTO candidates(run,query,ranking,rank,target,scores) VALUES(?,?,?,?,?,?)",
                         (self.run, query, ranking, rank, target, json.dumps(scores, sort_keys=True)))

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
        self._db.executemany("INSERT INTO translations VALUES(?,?,?,?)",
                             ((self.run, edition, u, t) for u, t in rows))

    def analysis(self, subject, task, output):
        """Record a computed analysis of a subject: a composition key, or two joined by '~'."""
        self._db.execute("INSERT INTO analyses VALUES(?,?,?,?)",
                         (self.run, subject, task, json.dumps(output, ensure_ascii=False, sort_keys=True)))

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
        self._db.executemany("INSERT INTO event_slots VALUES(?,?,?,?)", ((self.run, *row) for row in slots))
        self._db.executemany("INSERT INTO event_pairs VALUES(?,?,?,?,?,?,?)", ((self.run, *row) for row in pairs))
        self._db.executemany("INSERT INTO schemas VALUES(?,?,?,?,?)", (
            (self.run, s["id"], json.dumps(s["slots"]), s["score"], json.dumps(s.get("evidence") or {}))
            for s in schemas))

    def events(self, edition, events, texts=None):
        """Record an edition's events (entities.read): dicts of id, unit, start, stop, lemma, text,
        features, args and links. The predicate and every argument are exactly the characters
        [start, stop) of a unit of this edition's native text or, with `texts`, its translation;
        an argument's chain is one of the edition's chains recorded in this run; a link names
        another event of the edition. Ids increase in text order."""
        self._edition(edition)
        layer = "translation" if texts is not None else "native"
        chains = {r[0] for r in self._db.execute("SELECT id FROM chains WHERE run=? AND edition_id=?",
                                                  (self.run, edition))}
        ids = [e["id"] for e in events]
        if ids != sorted(set(ids)):
            raise ContractError("Event ids are unique and increase in text order")
        known, read = set(ids), {}

        def check(unit, start, stop, text, what):
            if self._locate(unit)[0] != edition:
                raise ContractError(f"{what} unit {unit} is not in {edition}")
            if unit not in read:
                read[unit] = (texts.get(unit, "") if texts is not None else
                              self._db.execute("SELECT text FROM units WHERE id=?", (unit,)).fetchone()[0])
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
            rows.append((self.run, edition, e["id"], e["unit"], e["start"], e["stop"], e["lemma"], e["text"], layer,
                         json.dumps(e["features"], sort_keys=True), json.dumps(e["args"], ensure_ascii=False),
                         json.dumps(e["links"], ensure_ascii=False)))
        self._db.executemany("INSERT INTO events VALUES(?,?,?,?,?,?,?,?,?,?,?,?)", rows)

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
        read, seen = {}, {i: set() for i in ids}
        counts = dict.fromkeys(ids, 0)
        rows = []
        for unit, start, stop, chain, text, kind in mentions:
            if self._locate(unit)[0] != edition:
                raise ContractError(f"Mention unit {unit} is not in {edition}")
            if chain not in counts:
                raise ContractError(f"Mention names unknown chain {chain}")
            if unit not in read:
                read[unit] = (texts.get(unit, "") if texts is not None else
                              self._db.execute("SELECT text FROM units WHERE id=?", (unit,)).fetchone()[0])
            if not 0 <= start < stop <= len(read[unit]) or read[unit][start:stop] != text:
                raise ContractError(f"Mention {text!r} is not characters {start}:{stop} of {unit} ({layer})")
            counts[chain] += 1
            seen[chain].add(unit)
            rows.append((self.run, edition, unit, start, stop, chain, text, kind, layer))
        if empty := [i for i, n in counts.items() if not n]:
            raise ContractError(f"Chains without mentions: {empty[:5]}")
        self._db.executemany("INSERT INTO chains VALUES(?,?,?,?,?,?,?,?)", (
            (self.run, edition, c["id"], c["label"], c.get("type"), counts[c["id"]], len(seen[c["id"]]),
             json.dumps(c.get("evidence") or {}, ensure_ascii=False)) for c in chains))
        self._db.executemany("INSERT INTO mentions VALUES(?,?,?,?,?,?,?,?,?)", rows)
