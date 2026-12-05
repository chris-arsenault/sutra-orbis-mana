"""Experiment harness: runs research methods on named slices with lineage and records their outputs.

An experiment is a module in backend/experiments/ that declares
  EXPERIMENT    its ID in docs/design/narrative-experiments.dataset.json
  PARAMS        default parameters, as JSON values
  SPACE_PARAMS  the parameters that hold embedding space specs; a None value is an unused space
  GENERATOR_PARAMS  the parameters that hold generator names (backend/generation.py); None is unused
  ROLE          "discovery" (default) or "evaluation"
  run(ctx)      the method, which reads and records only through ctx

Each execution is a run of stage `experiment`. Its fingerprint covers the module's code and the
backend modules it reaches, its parameters, the extract and spans outputs of the slice's editions,
the descriptor of every space and generator it may use and, for an evaluation, the judgments it
reads. Paid embedding and generation go through the run's --spend-limit. An
identical finished run is reused. A failed run stays in `runs` with its error and without outputs.

Outputs are rows keyed by run (backend/recording.py), so runs coexist and can be compared.
Evaluation judgments are reachable only from evaluation modules, so discovery code cannot read them.
"""

import hashlib
import importlib
import json
import os
import sys
from datetime import datetime, timezone
from itertools import groupby
from pathlib import Path
from types import ModuleType

import numpy as np

from .discovery.sequence import build as build_sequence
from .embedding import Budget, edition_vectors, space, space_key, text_vectors
from .entities import load as load_participants, load_events
from .generation import generate_many, generator, generator_key
from .graph import aligned_units
from .pipeline import fingerprint, now
from .recording import ContractError, Recorder, discard, outputs
from .slices import SLICES

ROLES = ("discovery", "evaluation")
# Source files reach an experiment through the slice's extract and spans digests, not its code.
INDIRECT = ("backend.sources", "backend.parsers", "backend.slices", "backend.source")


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


class Context(Recorder):
    """What a discovery experiment may read and record. Reads and records are limited to the slice."""

    def __init__(self, db, run, slice_, params, spaces, budget, log, generators=()):
        super().__init__(db, run)
        self.slice, self.params, self.log = slice_, params, log
        self.editions = list(slice_.editions)
        self.rng = np.random.default_rng(params.get("seed", 0))
        self._spaces, self._budget, self._generators = spaces, budget, set(generators)

    def generate(self, spec, tasks):
        """Validated answers of a declared generator to translation tasks, through the shared cache.
        Uncached requests need the run's --spend-limit."""
        if spec not in self._generators:
            raise ContractError("Generators an experiment uses are named in GENERATOR_PARAMS, so its fingerprint covers them")
        return generate_many(self._db, generator(spec), tasks, self._budget, f"experiment run {self.run}")

    def translations(self, edition):
        """The edition's materialized machine translation by unit id, or {} without one."""
        self._edition(edition)
        row = self._db.execute("SELECT run FROM materializations WHERE stage='translate' AND scope=?",
                               (edition,)).fetchone()
        return dict(self._db.execute("SELECT unit,text FROM translations WHERE run=?", (row[0],))) if row else {}

    def _edition(self, edition):
        if edition not in self.slice.editions:
            raise ContractError(f"{edition} is not in slice {self.slice.name}")

    def language(self, edition):
        self._edition(edition)
        return self._db.execute("SELECT language FROM editions WHERE id=?", (edition,)).fetchone()[0]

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

    def participants(self, edition, units=None):
        """The edition's participants from its materialized entities stage, indexed by `units`
        (default: the ids of its units with text, in order), or None when it has none."""
        self._edition(edition)
        row = self._db.execute("SELECT run FROM materializations WHERE stage='entities' AND scope=?",
                               (edition,)).fetchone()
        if not row:
            return None
        if units is None:
            units = [u["id"] for u in self.units(edition) if u["text"].strip()]
        return load_participants(self._db, row[0], edition, units)

    def events(self, edition):
        """The edition's events from its materialized entities stage, in order, or [] without one."""
        self._edition(edition)
        row = self._db.execute("SELECT run FROM materializations WHERE stage='entities' AND scope=?",
                               (edition,)).fetchone()
        return load_events(self._db, row[0], edition) if row else []

    def aligned(self, source, target):
        """Units of `source` mapped to the units of `target` that share their native reference."""
        self._edition(source)
        self._edition(target)
        return aligned_units(self._db, source, target)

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

    def sequence(self, edition, spec):
        """The edition's units with text as a discovery sequence in a declared space."""
        return build_sequence(edition, self.units(edition), self.vectors(edition, spec))

    def text_vectors(self, texts, spec, language):
        """Vectors for arbitrary texts (whole spans, for instance) in a declared space, through the
        cache and the spend guard. Oversized texts are refused rather than truncated."""
        resolved = self.space(spec)
        if too_long := [t for t in texts if resolved.too_long(resolved.prepare(t))]:
            raise ContractError(f"{len(too_long)} texts exceed the model input; embed their parts and pool them instead")
        return text_vectors(self._db, resolved, texts, self._budget, language, f"experiment run {self.run}")


class EvaluationContext(Context):
    """An evaluation experiment also reads and records judgments."""

    def __init__(self, *args, tracking=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._tracking = tracking

    def databricks_results(self, key):
        if self._tracking is None:
            raise ContractError("Set Databricks experiment tracking to evaluate a lakehouse run key")
        return self._tracking.ranked_results(key)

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
        # Machine translations and participants are inputs only where they were built.
        for stage in ("translate", "entities"):
            built = db.execute("SELECT output FROM materializations WHERE stage=? AND scope=?",
                               (stage, edition)).fetchone()
            if built:
                inputs[edition].append(f"{stage}:{built[0]}")
    return inputs


def execute(db, name, slice_name, overrides=None, spend_limit=None, force=False, holdout=False, log=print,
            *, tracking=None, snapshot=None):
    """Return (local run ID or Databricks run key, reused)."""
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
        if params[param] is None:  # an optional space the run does not use
            continue
        resolved = space(params[param])
        spaces[space_key(resolved)] = resolved
    generators = {params[p] for p in getattr(module, "GENERATOR_PARAMS", ()) if params[p] is not None}
    for spec in generators:
        generator(spec)  # an unknown name fails before the run starts
    role = getattr(module, "ROLE", "discovery")
    inputs = {"code": module_digest(module), "slice": slice_inputs(db, slice_), "spaces": sorted(spaces)}
    snapshot = snapshot or os.environ.get("SUTRA_EXPERIMENT_INPUT_SNAPSHOT")
    if snapshot:
        inputs["lakehouse_snapshot"] = snapshot
    if generators:
        inputs["generators"] = sorted(generator_key(generator(s)) for s in generators)
    if role == "evaluation":
        inputs["judgments"] = fingerprint(judgments(db))
    scope = f"{module.EXPERIMENT}/{name}/{slice_name}"
    print_ = fingerprint("experiment", scope, params, inputs)
    if tracking is None and any(os.environ.get(name) for name in (
        "SUTRA_MLFLOW_EXPERIMENT_ID", "SUTRA_EXPERIMENT_DELTA_URI", "SUTRA_EXPERIMENT_TABLE",
    )):
        from .databricks_runs import from_environment

        tracking = from_environment()
    if not force:
        existing = db.execute(
            """SELECT id FROM runs WHERE stage='experiment' AND fingerprint=? AND output IS NOT NULL
            ORDER BY id DESC LIMIT 1""", (print_,)).fetchone()
        if existing:
            return (tracking.publish(db, existing[0]) if tracking else existing[0]), True
        if tracking and (key := tracking.reuse(print_)):
            return key, True
    with db:
        run = db.execute(
            "INSERT INTO runs(stage,scope,fingerprint,params,inputs,started) VALUES('experiment',?,?,?,?,?)",
            (scope, print_, json.dumps(params, ensure_ascii=False), json.dumps(inputs),
             datetime.now(timezone.utc).isoformat()),
        ).lastrowid
    budget = Budget(db, spend_limit)
    context = (db, run, slice_, params, spaces, budget, log, generators)
    ctx = EvaluationContext(*context, tracking=tracking) if role == "evaluation" else Context(*context)
    try:
        module.run(ctx)
        recorded = outputs(db, run)
        stats = {
            "metrics": ctx._metrics, "counts": {t: len(rows) for t, rows in recorded.items() if rows},
            "spend": round(budget.spent, 6), "role": role, "slice role": slice_.role,
        }
        with db:
            db.execute("UPDATE runs SET output=?,stats=?,finished=? WHERE id=?",
                       (fingerprint(recorded, ctx._metrics), json.dumps(stats, ensure_ascii=False),
                        datetime.now(timezone.utc).isoformat(), run))
    except BaseException as error:
        db.rollback()
        with db:
            # Embedding commits as it goes, so outputs may have been committed with it.
            discard(db, run)
            db.execute("UPDATE runs SET stats=?,finished=? WHERE id=?",
                       (json.dumps({"error": f"{type(error).__name__}: {error}", "spend": round(budget.spent, 6)}),
                        datetime.now(timezone.utc).isoformat(), run))
        if tracking and isinstance(error, Exception):
            try:
                tracking.publish(db, run)
            except Exception as tracking_error:
                log(f"Databricks tracking failed for run {run}: {tracking_error}")
        raise
    return (tracking.publish(db, run, recorded) if tracking else run), False


def history(db, experiment=None):
    """Experiment runs, newest first, optionally for one registry ID."""
    rows = db.execute(
        "SELECT id,scope,params,stats,started,finished,output FROM runs WHERE stage='experiment'"
        + (" AND scope LIKE ?" if experiment else "") + " ORDER BY id DESC",
        (f"{experiment}/%",) if experiment else (),
    )
    return [{**dict(r), "params": json.loads(r["params"]), "stats": json.loads(r["stats"] or "{}")} for r in rows]
