"""The core of the Databricks experiment and evaluate jobs: research methods run on named slices.

An experiment is a module in sutra/experiments/ that declares
  EXPERIMENT    its ID in docs/design/narrative-experiments.dataset.json
  PARAMS        default parameters, as JSON values
  SPACE_PARAMS  the parameters that hold the embedding model; None is an unused model
  ROLE          "discovery" (default) or "evaluation"
  check(ctx)    optional: refuses inputs the method cannot use, before any work
  run(ctx)      the method, which reads and records only through ctx

The jobs (sutra/jobs/experiment.py, evaluate.py) load the slice's editions from the managed tables
into Inputs; everything here is plain Python over those rows, so unit tests run it on fixtures.
Validation happens before compute: an unknown module, slice, parameter or model, a holdout slice
without `holdout`, a module of the other job's role, a slice edition without silver rows, or a
module's own check fails before the MLflow run starts. The fingerprint covers the module's code and
the sutra modules it reaches, the parameters, the slice, the content of every input of the slice's
editions, the model and, for an evaluation, the judgments and the results it reads; the jobs reuse
an identical finished MLflow run. Outputs go through the recording contract (sutra/recording.py)
and are written by the job only after the method returns. Judgments are reachable only from the
evaluation context, which only the evaluate job builds.
"""

import hashlib
import importlib
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType

import numpy as np

from .discovery.entities import Participants
from .discovery.sequence import build as build_sequence
from .embedder import MODEL, setting  # Qwen3-Embedding-8B settings: instruction and dimensions
from .recording import ContractError, MemoryUnits, RunRecorder
from .slices import SLICES
from .sources import EDITIONS
from .sources import windows as window_rule
from .spans import window_rows

ROLES = ("discovery", "evaluation")
# The model's input limit in tokens; two UTF-8 bytes per token is a floor for the corpus languages.
INPUT_TOKENS = 32_000
# Source files reach an experiment through the content of the slice's inputs, not its code.
INDIRECT = ("sutra.sources", "sutra.parsers", "sutra.slices", "sutra.source")
# Outputs each job writes; anything else a module records fails the run.
WRITES = {
    "discovery": ("compositions", "composition_members", "containment", "alignments", "alignment_pairs",
                  "candidates", "chains", "mentions", "events", "event_slots", "event_pairs", "schemas", "analyses"),
    "evaluation": ("judgments",),
}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


def module_digest(module):
    """sha256 over an experiment module, this core and the sutra modules they reach."""
    seen, queue = set(), [module, sys.modules[__name__]]
    while queue:
        current = queue.pop()
        if current.__name__ in seen:
            continue
        seen.add(current.__name__)
        for value in vars(current).values():
            owner = value if isinstance(value, ModuleType) else sys.modules.get(getattr(value, "__module__", None) or "")
            if (owner and owner.__name__.startswith("sutra.") and getattr(owner, "__file__", None)
                    and not owner.__name__.startswith(INDIRECT)):
                queue.append(owner)
    root = Path(__file__).parents[1]
    h = hashlib.sha256()
    for name in sorted(seen):
        path = Path(sys.modules[name].__file__)
        h.update(str(path.relative_to(root)).encode() + b"\0" + path.read_bytes())
    return h.hexdigest()


def load(name):
    try:
        module = importlib.import_module(f"sutra.experiments.{name}")
    except ModuleNotFoundError as missing:
        raise ContractError(f"Unknown experiment module {name}") from missing
    missing = [a for a in ("EXPERIMENT", "PARAMS", "run") if not hasattr(module, a)]
    if missing:
        raise ContractError(f"Experiment module {name} lacks {', '.join(missing)}")
    if getattr(module, "ROLE", "discovery") not in ROLES:
        raise ContractError(f"Experiment module {name} has an unknown ROLE")
    if getattr(module, "GENERATOR_PARAMS", ()):
        raise ContractError(f"Experiment module {name} asks for a text generator; translations come from Claude sessions")
    return module


@dataclass
class Plan:
    """A validated request: the module, the slice and the full parameters."""
    name: str
    module: ModuleType
    slice: object
    params: dict
    role: str

    @property
    def uses_model(self):
        return any(self.params[p] is not None for p in getattr(self.module, "SPACE_PARAMS", ()))


def plan(name, slice_name, overrides=None, *, role, holdout=False):
    """Validate a request before any input is read."""
    module = load(name)
    module_role = getattr(module, "ROLE", "discovery")
    if module_role != role:
        job = "evaluate" if module_role == "evaluation" else "experiment"
        raise ContractError(f"{name} is a {module_role} module; run it with the {job} job")
    if slice_name not in SLICES:
        raise ContractError(f"Unknown slice {slice_name}; slices: {', '.join(sorted(SLICES))}")
    slice_ = SLICES[slice_name]
    if slice_.role == "holdout" and not holdout:
        raise ContractError(f"{slice_name} is a holdout slice; run it only for a final evaluation, with holdout")
    overrides = overrides or {}
    if not isinstance(overrides, dict):
        raise ContractError("Parameter overrides are a JSON object")
    if unknown := sorted(set(overrides) - set(module.PARAMS)):
        raise ContractError(f"{name} has no parameters {unknown}; it has {sorted(module.PARAMS)}")
    params = json.loads(json.dumps({**module.PARAMS, **overrides}))
    for param in getattr(module, "SPACE_PARAMS", ()):
        if params[param] is not None:
            try:
                setting(params[param])
            except ValueError as error:
                raise ContractError(f"{param}: {error}") from None
    return Plan(name, module, slice_, params, role)


@dataclass
class Inputs:
    """The slice's rows from the managed tables, as the jobs load them.

    editions: edition id -> silver.editions row (language, work, tradition, ...)
    units: edition id -> silver.units rows (id, pos, section, ref, text, input_sha) in source order
    parses: edition id -> the edition's current enrichment.parses row with chains, mentions and
        events decoded from JSON (entities.read's output)
    translations: edition id -> {unit id: text} of one Claude translation per unit
    alignments: (src, dst) unit pairs of gold.witness_alignments within the slice
    judgments: evaluation.judgments rows (evaluate only)
    results: discovery MLflow run id -> [(subject, score)] best first (evaluate only)
    """
    editions: dict
    units: dict
    parses: dict = field(default_factory=dict)
    translations: dict = field(default_factory=dict)
    alignments: list = field(default_factory=list)
    judgments: list = field(default_factory=list)
    results: dict = field(default_factory=dict)


def check_inputs(plan_, inputs):
    """Every slice edition has silver rows."""
    if missing := [e for e in plan_.slice.editions if not inputs.units.get(e) or e not in inputs.editions]:
        raise ContractError(f"Parse these slice editions with the corpus job first: {', '.join(missing)}")


def edition_digest(inputs, edition):
    """Content digest of everything the slice reads about one edition."""
    e = inputs.editions[edition]
    parse = inputs.parses.get(edition)
    return digest({
        "edition": {k: e.get(k) for k in ("language", "work", "tradition", "alignment_key", "artifact_sha256",
                                          "source_code_sha")},
        "units": [(u["id"], u["pos"], u["section"], u["ref"], u["input_sha"]) for u in inputs.units[edition]],
        "parse": (parse["layer"], parse["parser"], parse["texts_sha"]) if parse else None,
        "translations": digest(sorted(inputs.translations.get(edition, {}).items())),
        "alignments": digest(sorted(p for p in inputs.alignments if edition in (unit_edition(p[0]), unit_edition(p[1])))),
    })


def unit_edition(unit):
    return unit.split("/", 1)[0]


def fingerprint(plan_, inputs):
    """(fingerprint, the record it digests) of a validated run over its loaded inputs."""
    record = {
        "code": module_digest(plan_.module), "module": plan_.name, "experiment": plan_.module.EXPERIMENT,
        "role": plan_.role, "params": plan_.params,
        "slice": {"name": plan_.slice.name, "role": plan_.slice.role, "editions": list(plan_.slice.editions)},
        "inputs": {e: edition_digest(inputs, e) for e in plan_.slice.editions},
        "model": MODEL if plan_.uses_model else None,
    }
    if plan_.role == "evaluation":
        record["judgments"] = digest(inputs.judgments)
        record["results"] = digest(inputs.results)
    return digest(record), record


class Context(RunRecorder):
    """What a discovery experiment may read and record. Reads and records are limited to the slice."""

    def __init__(self, plan_, inputs, embedder=None, log=print):
        editions = list(plan_.slice.editions)
        super().__init__(MemoryUnits([{**u, "edition_id": e} for e in editions for u in inputs.units[e]]))
        self.slice, self.params, self.log, self.editions = plan_.slice, plan_.params, log, editions
        self.rng = np.random.default_rng(self.params.get("seed", 0))
        self._inputs, self._embedder, self._uses_model = inputs, embedder, plan_.uses_model

    def _edition(self, edition):
        if edition not in self.slice.editions:
            raise ContractError(f"{edition} is not in slice {self.slice.name}")

    def language(self, edition):
        self._edition(edition)
        return self._inputs.editions[edition]["language"]

    def work(self, edition):
        self._edition(edition)
        return self._inputs.editions[edition]["work"]

    def units(self, edition):
        """Native units in source order, blank ones included, as dicts of id, pos, section, ref, text."""
        self._edition(edition)
        return [{k: u[k] for k in ("id", "pos", "section", "ref", "text")} for u in self._inputs.units[edition]]

    def windows(self, edition):
        """Mechanical windows in source order, as (window id, [unit ids]), under the source's rule."""
        self._edition(edition)
        _, members = window_rows(edition, [(u["id"], u["section"]) for u in self._inputs.units[edition]],
                                 window_rule(EDITIONS[edition]))
        out = {}
        for key, unit, _ in members:
            out.setdefault(key, []).append(unit)
        return list(out.items())

    def translations(self, edition):
        """The edition's Claude translation by unit id, or {} without one."""
        self._edition(edition)
        return dict(self._inputs.translations.get(edition, {}))

    def parse_layer(self, edition):
        """'native' or 'translation': the text the edition's participants were read from, or None."""
        self._edition(edition)
        parse = self._inputs.parses.get(edition)
        return parse["layer"] if parse else None

    def participants(self, edition, units=None):
        """The edition's participants from its parse, indexed by `units` (default: the ids of its
        units with text, in order), or None when it has none."""
        self._edition(edition)
        parse = self._inputs.parses.get(edition)
        if not parse:
            return None
        if units is None:
            units = [u["id"] for u in self._inputs.units[edition] if u["text"].strip()]
        return Participants(units, [(m[0], m[3]) for m in parse["mentions"]],
                            {c["id"]: c["label"] for c in parse["chains"]})

    def events(self, edition):
        """The edition's events from its parse, in order, or [] without one."""
        self._edition(edition)
        parse = self._inputs.parses.get(edition)
        return sorted(parse["events"], key=lambda e: e["id"]) if parse else []

    def aligned(self, source, target):
        """Units of `source` mapped to the units of `target` that share their native reference."""
        self._edition(source)
        self._edition(target)
        position = {u["id"]: u["pos"] for u in self._inputs.units[target]}
        mapping = {}
        for a, b in self._inputs.alignments:
            for left, right in ((a, b), (b, a)):
                if unit_edition(left) == source and right in position:
                    mapping.setdefault(left, []).append(right)
        return {u: sorted(set(vs), key=position.get) for u, vs in mapping.items()}

    def space(self, spec):
        """The embedding setting a parameter names (sutra/embedder.py setting)."""
        if not self._uses_model:
            raise ContractError("This run names no embedding setting in SPACE_PARAMS")
        if self._embedder is None:
            raise ContractError("This run has no embedder")
        try:
            return setting(spec)
        except ValueError as error:
            raise ContractError(str(error)) from None

    def vectors(self, edition, spec):
        """Unit vectors of an edition's units with text under an embedding setting, through the
        embeddings cache. Embedding a missing text needs the job's max_usd."""
        self._edition(edition)
        setting_ = self.space(spec)
        units = [u for u in self._inputs.units[edition] if u["text"].strip()]
        vectors = self._embedder.vectors([u["text"] for u in units], setting_) if units else []
        return {u["id"]: np.asarray(v) for u, v in zip(units, vectors, strict=True)}

    def sequence(self, edition, spec):
        """The edition's units with text as a discovery sequence."""
        return build_sequence(edition, self.units(edition), self.vectors(edition, spec))

    def pooled(self, vectors, units):
        """The normalized mean of the vectors of these units that have one, or None."""
        found = [vectors[u] for u in units if u in vectors]
        if not found:
            return None
        mean = np.mean(found, axis=0)
        return mean / np.linalg.norm(mean)

    def text_vectors(self, texts, spec, language=None):
        """Vectors for arbitrary texts (whole spans, for instance), through the embeddings cache.
        Oversized texts are refused rather than truncated."""
        setting_ = self.space(spec)
        if too_long := [t for t in texts if len(t.encode()) // 2 > INPUT_TOKENS]:
            raise ContractError(f"{len(too_long)} texts exceed the model input; embed their parts and pool them instead")
        return [np.asarray(v) for v in self._embedder.vectors(list(texts), setting_)] if texts else []


class EvaluationContext(Context):
    """An evaluation also reads judgments and the results of discovery runs, and records judgments."""

    def judgments(self):
        """Judgments loaded from evaluation.judgments, oldest first, then those this run recorded."""
        return list(self._inputs.judgments) + [{**j, "mlflow_run_id": None} for j in self.rows["judgments"]]

    def judge(self, subject, verdict, rationale, evidence, source):
        self.judgment(subject, verdict, rationale, evidence, source)

    def results(self, run):
        """(subject, score) of a discovery run's alignments, else its candidates, best first."""
        if run not in self._inputs.results:
            raise ContractError(f"Discovery run {run} was not loaded for this evaluation")
        return list(self._inputs.results[run])


def context(plan_, inputs, embedder=None, log=print):
    check_inputs(plan_, inputs)
    ctx = (EvaluationContext if plan_.role == "evaluation" else Context)(plan_, inputs, embedder, log)
    if check := getattr(plan_.module, "check", None):
        check(ctx)
    return ctx


def execute(plan_, ctx):
    """Run the method; return the rows to write by output table, and the run's statistics."""
    plan_.module.run(ctx)
    if stray := [t for t, rows in ctx.rows.items() if rows and t not in WRITES[plan_.role]]:
        raise ContractError(f"A {plan_.role} run cannot record {', '.join(stray)}")
    rows = {t: ctx.rows[t] for t in WRITES[plan_.role] if ctx.rows[t]}
    return rows, {"metrics": ctx._metrics, "counts": {t: len(r) for t, r in rows.items()}}


def ranked_results(alignments, compositions, candidates):
    """(subject, score) of one discovery run, best first: its alignments between compositions by
    normalized score, else its candidates by rank, scored by their fused score."""
    keys = {c["id"]: c["key"] for c in compositions}
    found = [(f"{keys[a['left_composition']]}~{keys[a['right_composition']]}", a["normalized"])
             for a in alignments if a["left_composition"] in keys and a["right_composition"] in keys]
    if found:
        return sorted(found, key=lambda r: -(r[1] if r[1] is not None else float("-inf")))
    ordered = sorted(candidates, key=lambda c: (c["rank"], c["query"], c["ranking"]))
    return [(f"{c['query']}~{c['target']}", json.loads(c["scores"]).get("fused", -c["rank"])) for c in ordered]
