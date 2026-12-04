"""Experiment harness: runs research methods on named slices with lineage and records their outputs.

An experiment is a module in backend/experiments/ that declares
  EXPERIMENT    its ID in docs/design/narrative-experiments.dataset.json
  PARAMS        default parameters, as JSON values
  SPACE_PARAMS  the parameters that hold embedding space specs (optional)
  ROLE          "discovery" (default) or "evaluation"
  run(ctx)      the method, which reads and records only through ctx

Each execution is a run of stage `experiment`. Its fingerprint covers the module's code and the
backend modules it reaches, its parameters, the extract and spans outputs of the slice's editions,
the descriptor of every space it may use and, for an evaluation, the judgments it reads. An
identical finished run is reused. A failed run stays in `runs` with its error and without outputs.

Outputs are rows keyed by run, so runs coexist and can be compared: compositions and their
containment, alignments, retrieval candidates and metrics. Recording enforces the data contract
in docs/design/narrative-discovery.md. Evaluation judgments are reachable only from evaluation
modules, so discovery code cannot read them.
"""

import bisect
import hashlib
import importlib
import json
import sys
from itertools import groupby
from pathlib import Path
from types import ModuleType

import numpy as np

from .embedding import Budget, edition_vectors, space, space_key
from .pipeline import fingerprint, now
from .slices import SLICES

# The rows each run owns, in a stable column order without the run itself.
OUTPUTS = {
    "compositions": "id,edition_id,scale,first,last,origins,gaps,evidence",
    "composition_members": "composition,pos,unit",
    "containment": "parent,child",
    "alignments": "id,left_edition,right_edition,left_composition,right_composition,raw,normalized,"
                  "left_coverage,right_coverage,evidence",
    "alignment_pairs": "alignment,pos,left_unit,right_unit,score",
    "candidates": "query,rank,target,scores",
    "judgments": "subject,verdict,rationale,evidence,source",
}
ROLES = ("discovery", "evaluation")
# Source files reach an experiment through the slice's extract and spans digests, not its code.
INDIRECT = ("backend.sources", "backend.parsers", "backend.slices", "backend.source")


class ContractError(ValueError):
    pass


def module_digest(module):
    """sha256 over an experiment module, this harness and the backend modules they reach."""
    seen, queue = set(), [module, sys.modules[__name__]]
    while queue:
        current = queue.pop()
        if current.__name__ in seen:
            continue
        seen.add(current.__name__)
        for value in vars(current).values():
            owner = value if isinstance(value, ModuleType) else sys.modules.get(getattr(value, "__module__", None) or "")
            if (owner and owner.__name__.startswith("backend.") and getattr(owner, "__file__", None)
                    and not owner.__name__.startswith(INDIRECT)):
                queue.append(owner)
    root = Path(__file__).parents[1]
    h = hashlib.sha256()
    for name in sorted(seen):
        path = Path(sys.modules[name].__file__)
        h.update(str(path.relative_to(root)).encode() + b"\0" + path.read_bytes())
    return h.hexdigest()


class Context:
    """What a discovery experiment may read and record. Reads are limited to the slice."""

    def __init__(self, db, run, slice_, params, spaces, budget, log):
        self._db, self.run, self.slice, self.params, self.log = db, run, slice_, params, log
        self.editions = list(slice_.editions)
        self.rng = np.random.default_rng(params.get("seed", 0))
        self._spaces, self._budget = spaces, budget
        self._metrics, self._next = {}, {"compositions": 0, "alignments": 0}
        self._memberships, self._members, self._units, self._texts = {}, {}, {}, {}
        self._contains = set()

    # -- reading ---------------------------------------------------------------------------

    def _edition(self, edition):
        if edition not in self.slice.editions:
            raise ContractError(f"{edition} is not in slice {self.slice.name}")

    def units(self, edition):
        """Native units in source order, blank ones included, as dicts of id, pos, section, ref, text."""
        self._edition(edition)
        return [dict(r) for r in self._db.execute(
            "SELECT id,pos,section,ref,text FROM units WHERE edition_id=? ORDER BY pos", (edition,))]

    def windows(self, edition):
        """Mechanical windows in source order, as (span id, [unit ids])."""
        self._edition(edition)
        rows = self._db.execute(
            """SELECT m.span,m.unit,u.pos FROM members m JOIN spans s ON s.id=m.span JOIN units u ON u.id=m.unit
            WHERE s.edition_id=? AND s.kind='window' ORDER BY m.span,m.pos""", (edition,))
        windows = [(span, [(u, p) for _, u, p in group]) for span, group in groupby(rows, lambda r: r[0])]
        return [(span, [u for u, _ in members]) for span, members in sorted(windows, key=lambda w: w[1][0][1])]

    def space(self, spec):
        resolved = space(spec)
        if space_key(resolved) not in self._spaces:
            raise ContractError("Spaces an experiment uses are named in SPACE_PARAMS, so its fingerprint covers them")
        return resolved

    def vectors(self, edition, spec):
        """Unit and span vectors of an edition in a declared space, through the shared cache.
        Paid embedding of missing inputs needs the run's --spend-limit."""
        self._edition(edition)
        return edition_vectors(self._db, self.space(spec), edition, self._budget, f"experiment run {self.run}")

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

    # -- recording ---------------------------------------------------------------------------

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
        key = (edition, tuple(units))
        if key in self._memberships:
            cid = self._merge(self._memberships[key], origin, evidence)
        else:
            self._next["compositions"] += 1
            cid = self._next["compositions"]
            gap_rows = [{"after": units[i], "before": units[i + 1], "omitted": n, "evidence": ev}
                        for (i, n), ev in zip(gaps, gap_evidence)]
            self._db.execute(
                "INSERT INTO compositions VALUES(?,?,?,?,?,?,?,?,?)",
                (self.run, cid, edition, None if scale is None else str(scale), positions[0], positions[-1],
                 json.dumps([origin]), json.dumps(gap_rows, ensure_ascii=False),
                 json.dumps({origin: evidence}, ensure_ascii=False)),
            )
            self._db.executemany("INSERT INTO composition_members VALUES(?,?,?,?)",
                                 ((self.run, cid, i, u) for i, u in enumerate(units)))
            self._memberships[key] = cid
            self._members[cid] = (edition, frozenset(units))
        for child in children:
            self.contain(cid, child)
        return cid

    def contain(self, parent, child):
        """Record that a composition strictly contains another of the same edition. A composition
        may sit in several hierarchies; strict containment keeps them acyclic."""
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

    def candidate(self, query, rank, target, scores):
        """Record one ranked retrieval result: query and target are unit or span ids, or
        'composition:<id>' of this run; scores holds every score that produced the rank."""
        if not isinstance(rank, int) or rank < 1:
            raise ContractError("Ranks start at 1")
        self._db.execute("INSERT INTO candidates VALUES(?,?,?,?,?)",
                         (self.run, query, rank, target, json.dumps(scores, sort_keys=True)))


class EvaluationContext(Context):
    """An evaluation experiment also reads and records judgments."""

    def judgments(self):
        return judgments(self._db)

    def judge(self, subject, verdict, rationale, evidence, source):
        record_judgment(self._db, subject, verdict, rationale, evidence, source, self.run)


def judgments(db):
    return [dict(r) for r in db.execute(
        "SELECT id,subject,verdict,rationale,evidence,source,run,at FROM judgments ORDER BY id")]


def record_judgment(db, subject, verdict, rationale, evidence, source, run=None):
    """An evaluation-only judgment: what was judged, the verdict, why, the cited source evidence
    and who or what judged it (agent source review, a named scholarly source, an evaluation run)."""
    if not all(str(v).strip() for v in (subject, verdict, rationale, source)) or not evidence:
        raise ContractError("A judgment names its subject, verdict, rationale, evidence and source")
    return db.execute(
        "INSERT INTO judgments(subject,verdict,rationale,evidence,source,run,at) VALUES(?,?,?,?,?,?,?)",
        (subject, verdict, rationale, json.dumps(evidence, ensure_ascii=False), source, run, now()),
    ).lastrowid


def load(name):
    module = importlib.import_module(f"backend.experiments.{name}")
    missing = [a for a in ("EXPERIMENT", "PARAMS", "run") if not hasattr(module, a)]
    if missing:
        raise ContractError(f"Experiment module {name} lacks {', '.join(missing)}")
    if getattr(module, "ROLE", "discovery") not in ROLES:
        raise ContractError(f"Experiment module {name} has an unknown ROLE")
    return module


def slice_inputs(db, slice_):
    inputs = {}
    for edition in slice_.editions:
        outputs_ = [db.execute("SELECT output FROM materializations WHERE stage=? AND scope=?",
                               (stage, edition)).fetchone() for stage in ("extract", "spans")]
        if not all(outputs_):
            raise ContractError(f"Build extract and spans for {edition} before experimenting on it")
        inputs[edition] = [o[0] for o in outputs_]
    return inputs


def outputs(db, run):
    return {t: [tuple(r) for r in db.execute(f"SELECT {columns} FROM {t} WHERE run=? ORDER BY rowid", (run,))]
            for t, columns in OUTPUTS.items()}


def execute(db, name, slice_name, overrides=None, spend_limit=None, force=False, holdout=False, log=print):
    """Run an experiment module on a slice, or return the identical finished run. Returns
    (run id, reused)."""
    module = load(name)
    if slice_name not in SLICES:
        raise ContractError(f"Unknown slice {slice_name}; slices: {', '.join(sorted(SLICES))}")
    slice_ = SLICES[slice_name]
    if slice_.role == "holdout" and not holdout:
        raise ContractError(f"{slice_name} is a holdout slice; run it only for a final evaluation, with --holdout")
    overrides = overrides or {}
    if unknown := sorted(set(overrides) - set(module.PARAMS)):
        raise ContractError(f"{name} has no parameters {unknown}; it has {sorted(module.PARAMS)}")
    params = {**module.PARAMS, **overrides}
    spaces = {}
    for param in getattr(module, "SPACE_PARAMS", ()):
        resolved = space(params[param])
        spaces[space_key(resolved)] = resolved
    role = getattr(module, "ROLE", "discovery")
    inputs = {"code": module_digest(module), "slice": slice_inputs(db, slice_), "spaces": sorted(spaces)}
    if role == "evaluation":
        inputs["judgments"] = fingerprint(judgments(db))
    scope = f"{module.EXPERIMENT}/{name}/{slice_name}"
    print_ = fingerprint("experiment", scope, params, inputs)
    if not force:
        existing = db.execute(
            """SELECT id FROM runs WHERE stage='experiment' AND fingerprint=? AND output IS NOT NULL
            ORDER BY id DESC LIMIT 1""", (print_,)).fetchone()
        if existing:
            return existing[0], True
    with db:
        run = db.execute(
            "INSERT INTO runs(stage,scope,fingerprint,params,inputs,started) VALUES('experiment',?,?,?,?,?)",
            (scope, print_, json.dumps(params, ensure_ascii=False), json.dumps(inputs), now()),
        ).lastrowid
    budget = Budget(db, spend_limit)
    ctx = (EvaluationContext if role == "evaluation" else Context)(db, run, slice_, params, spaces, budget, log)
    try:
        module.run(ctx)
        recorded = outputs(db, run)
        stats = {
            "metrics": ctx._metrics, "counts": {t: len(rows) for t, rows in recorded.items() if rows},
            "spend": round(budget.spent, 6), "role": role, "slice role": slice_.role,
        }
        with db:
            db.execute("UPDATE runs SET output=?,stats=?,finished=? WHERE id=?",
                       (fingerprint(recorded, ctx._metrics), json.dumps(stats, ensure_ascii=False), now(), run))
    except BaseException as error:
        db.rollback()
        with db:
            # Embedding commits as it goes, so outputs may have been committed with it.
            for table in OUTPUTS:
                db.execute(f"DELETE FROM {table} WHERE run=?", (run,))
            db.execute("UPDATE runs SET stats=?,finished=? WHERE id=?",
                       (json.dumps({"error": f"{type(error).__name__}: {error}", "spend": round(budget.spent, 6)}),
                        now(), run))
        raise
    return run, False


def history(db, experiment=None):
    """Experiment runs, newest first, optionally for one registry ID."""
    rows = db.execute(
        "SELECT id,scope,params,stats,started,finished,output FROM runs WHERE stage='experiment'"
        + (" AND scope LIKE ?" if experiment else "") + " ORDER BY id DESC",
        (f"{experiment}/%",) if experiment else (),
    )
    return [{**dict(r), "params": json.loads(r["params"]), "stats": json.loads(r["stats"] or "{}")} for r in rows]
