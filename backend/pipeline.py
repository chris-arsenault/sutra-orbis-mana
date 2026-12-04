"""Source-scoped builds with lineage.

Stages and their scopes:
  extract    edition   pinned artifact + source file  -> edition record, units, locators, inventory
  spans      edition   units + window rule -> windows and their members
  embed      edition   units and windows in the active space's languages -> embedding inputs
                       (vectors cached by input digest; paid spaces spend under a Budget)
  index      corpus    activates the embedding space over every embedded edition
  structure  edition   containment, order and membership edges
  align      group     aligned-witness edges for editions sharing a native reference system
  neighbors  kind      cross-tradition semantic neighbors for units and windows

A stage's fingerprint hashes its parameters and the output digests of the stages it reads. It
reruns when the fingerprint differs from the one materialized. An upstream rerun that reproduces
its output leaves downstream fingerprints unchanged, so nothing below it rebuilds.

Every run is a row in `runs`; every derived row carries the run that produced it.
"""

import json
import sqlite3
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime, timezone

from . import graph
from .corpus import artifact_path, digest, download
from .embedding import Budget, Index, active, edition_inputs, embed_missing, estimate, recipe, space_key
from .sources import EDITIONS, SOURCE_OF, SOURCES, alignment, code_digest, windows
from .spans import edition_spans

STAGES = ("extract", "spans", "embed", "index", "structure", "align", "neighbors")
KINDS = ("unit", "window")


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def fingerprint(*parts):
    return digest(json.dumps(parts, sort_keys=True, ensure_ascii=False, default=list).encode())


def native_rows(edition, raw):
    """Units as (section, ref, text, locator) after the contract checks every source shares."""
    module = SOURCES[SOURCE_OF[edition.id]]
    rows = [tuple(r) + (None,) * (4 - len(r)) for r in module.units(edition, raw)]
    if any(not ref or not isinstance(text, str) for _, ref, text, _ in rows):
        raise ValueError("Missing native units or references")
    if not rows and not getattr(module, "EMPTY_OK", False):
        raise ValueError("The source yielded no native units")
    if rows and not getattr(module, "BLANK_OK", False) and not any(t.strip() for _, _, t, _ in rows):
        raise ValueError("Every native unit is blank")
    return rows


class Build:
    def __init__(self, db, editions=None, stages=STAGES, force=False, dry_run=False, log=print,
                 spend_limit=None, space=None):
        self.db = db
        self.space = space or active()
        self.budget = Budget(db, spend_limit)
        self.paid = {"tokens": 0, "texts": 0}
        self.selected = sorted(editions) if editions is not None else sorted(EDITIONS)
        self.stages = stages
        self.force = force
        self.dry_run = dry_run
        self.log = log
        self.materialized = {
            (r["stage"], r["scope"]): dict(r) for r in db.execute("SELECT * FROM materializations")
        }
        self.pending = set()
        self.failed = {}
        self.plan = []
        self._key = None

    # -- bookkeeping ------------------------------------------------------------------------

    def output(self, stage, scope):
        current = self.materialized.get((stage, scope))
        return current["output"] if current else None

    def upstream_pending(self, *keys):
        return any(key in self.pending for key in keys)

    def run(self, stage, scope, params, inputs, work, upstream=()):
        """Run one stage for one scope when stale. `work(run)` writes rows and returns
        (output digest, stats). Returns True when the stage ran or would run."""
        if stage not in self.stages:
            return False
        print_ = fingerprint(stage, scope, params, inputs)
        current = self.materialized.get((stage, scope))
        if self.force:
            reason = "forced"
        elif self.dry_run and self.upstream_pending(*upstream):
            reason = "upstream will rerun"
        elif not current:
            reason = "never built"
        elif current["fingerprint"] != print_:
            reason = self.explain(current["run"], params, inputs)
        else:
            return False
        self.plan.append((stage, scope, reason))
        if self.dry_run:
            self.pending.add((stage, scope))
            return True
        started = now()
        with self.db:
            cursor = self.db.execute(
                "INSERT INTO runs(stage,scope,fingerprint,params,inputs,started) VALUES(?,?,?,?,?,?)",
                (stage, scope, print_, json.dumps(params, ensure_ascii=False, default=list),
                 json.dumps(inputs, ensure_ascii=False, default=list), started),
            )
            run = cursor.lastrowid
            output, stats = work(run)
            self.db.execute(
                "UPDATE runs SET output=?,stats=?,finished=? WHERE id=?",
                (output, json.dumps(stats, ensure_ascii=False), now(), run),
            )
            self.db.execute(
                "INSERT OR REPLACE INTO materializations VALUES(?,?,?,?,?)",
                (stage, scope, run, print_, output),
            )
        changed = not current or current["output"] != output
        self.materialized[(stage, scope)] = {"run": run, "fingerprint": print_, "output": output}
        self.log(f"{stage} {scope}: run {run}, {reason}{'' if changed else ', output unchanged'} {stats or ''}".rstrip())
        return True

    def explain(self, run, params, inputs):
        row = self.db.execute("SELECT params,inputs FROM runs WHERE id=?", (run,)).fetchone()
        old_params, old_inputs = json.loads(row["params"]), json.loads(row["inputs"])
        params = json.loads(json.dumps(params, default=list))
        inputs = json.loads(json.dumps(inputs, default=list))
        changed = [f"param {k}" for k in sorted(set(params) | set(old_params)) if params.get(k) != old_params.get(k)]
        if isinstance(inputs, dict) and isinstance(old_inputs, dict):
            keys = [k for k in sorted(set(inputs) | set(old_inputs)) if inputs.get(k) != old_inputs.get(k)]
            changed += [f"input {k}" for k in keys[:5]] + ([f"{len(keys) - 5} more inputs"] if len(keys) > 5 else [])
        return "changed: " + ", ".join(changed) if changed else "fingerprint changed"

    def key(self):
        if self._key is None:
            self._key = space_key(self.space)
        return self._key

    def embeds(self, edition):
        return EDITIONS[edition].language in self.space.languages

    # -- stages ------------------------------------------------------------------------------

    def extract(self, edition):
        e = EDITIONS[edition]
        source = SOURCE_OF[edition]
        params = {"edition": asdict(e), "source": source, "code": code_digest(source)}

        def work(run):
            previous = self.db.execute(
                "SELECT digest FROM editions WHERE url=? AND digest IS NOT NULL LIMIT 1", (e.url,)
            ).fetchone()
            raw = download(e.url, e.sha256 or (previous[0] if previous else ""))
            if e.sha256 and digest(raw) != e.sha256:
                raise ValueError("Source bytes differ from the pinned edition checksum")
            rows = native_rows(e, raw)
            plain = [r[:3] for r in rows]
            expected = SOURCES[source].inventory(e, raw, plain)
            output = fingerprint(rows, expected)
            self.db.execute(
                """INSERT INTO editions VALUES(?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET
                work=excluded.work,tradition=excluded.tradition,edition=excluded.edition,
                language=excluded.language,status=excluded.status,rights=excluded.rights,url=excluded.url,
                digest=excluded.digest,source=excluded.source,family=excluded.family,run=excluded.run""",
                (e.id, e.work, e.tradition, e.edition, e.language, e.status, e.rights, e.url,
                 digest(raw), source, e.family, run),
            )
            if output != self.output("extract", edition):
                self.db.execute("DELETE FROM spans WHERE edition_id=?", (e.id,))
                self.db.execute("DELETE FROM units WHERE edition_id=?", (e.id,))
                self.db.executemany(
                    "INSERT INTO units VALUES(?,?,?,?,?,?,?)",
                    ((f"{e.id}/{ref}", e.id, i, sect, ref, txt, run) for i, (sect, ref, txt, _) in enumerate(rows)),
                )
                self.db.executemany(
                    "INSERT INTO locators VALUES(?,?)",
                    ((f"{e.id}/{ref}", json.dumps(loc, ensure_ascii=False)) for _, ref, _, loc in rows if loc is not None),
                )
            else:
                self.db.execute("UPDATE units SET run=? WHERE edition_id=?", (run, e.id))
            self.db.execute(
                "INSERT OR REPLACE INTO source_inventory VALUES(?,?,?,?)",
                (e.id, expected, sum(bool(t.strip()) for _, _, t in plain), len({s for s, _, _ in plain})),
            )
            self.db.execute("DELETE FROM attempts WHERE edition_id=?", (e.id,))
            return output, {"units": len(rows), "inventory": expected, "artifact": digest(raw)}

        try:
            return self.run("extract", edition, params, {"artifact": e.url, "sha256": e.sha256}, work)
        except (ValueError, KeyError, IndexError, StopIteration, OSError, sqlite3.Error) as error:
            self.failed[edition] = str(error) or type(error).__name__
            with self.db:
                self.db.execute(
                    "INSERT OR REPLACE INTO attempts VALUES(?,?,?)", (edition, self.failed[edition], now())
                )
            self.log(f"extract {edition}: failed ({self.failed[edition]})")
            return False

    def spans(self, edition):
        e = EDITIONS[edition]
        rule = windows(e)

        def work(run):
            spans, members = edition_spans(self.db, edition, rule)
            self.db.execute("DELETE FROM spans WHERE edition_id=?", (edition,))
            self.db.executemany("INSERT INTO spans VALUES(?,?,?,?,?,?)", (s + (run,) for s in spans))
            self.db.executemany("INSERT INTO members VALUES(?,?,?)", members)
            return fingerprint(spans, members), {"window": len(spans)}

        return self.run(
            "spans", edition, {"windows": asdict(rule)}, {"units": self.output("extract", edition)}, work,
            upstream=[("extract", edition)],
        )

    def embed(self, edition):
        if not self.embeds(edition) or "embed" not in self.stages:
            return False
        key = self.key()
        inputs = {"units": self.output("extract", edition), "spans": self.output("spans", edition)}

        def work(run):
            rows, missing = edition_inputs(self.db, edition, self.space, key)
            embed_missing(self.db, self.space, key, missing, self.budget, EDITIONS[edition].language, f"embed {edition}")
            self.db.execute("DELETE FROM inputs WHERE space=? AND edition_id=?", (key, edition))
            self.db.executemany(
                "INSERT INTO inputs VALUES(?,?,?,?,?,?,?,?)",
                ((key, entity, part, lo, hi, h, edition, run) for entity, part, lo, hi, h in rows),
            )
            return fingerprint(rows), {"inputs": len(rows), "embedded": len(missing)}

        ran = self.run(
            "embed", edition, {"space": json.loads(key), "recipe": recipe(self.space)}, inputs, work,
            upstream=[("extract", edition), ("spans", edition)],
        )
        if ran and self.dry_run and self.space.price and self.output("spans", edition):
            # Uncached texts this edition would send to the paid model, as of the current spans.
            _, missing = edition_inputs(self.db, edition, self.space, key)
            self.paid["tokens"] += sum(estimate(t) for t in missing.values())
            self.paid["texts"] += len(missing)
        return ran

    def embedded(self):
        """Indexed editions with what neighbor eligibility depends on: vectors, work, tradition.
        Only editions with inputs in the active space count; an embed materialized under another
        space is stale, not embedded."""
        current = {r[0] for r in self.db.execute("SELECT DISTINCT edition_id FROM inputs WHERE space=?", (self.key(),))}
        return {
            e: fingerprint(self.output("embed", e), EDITIONS[e].work, EDITIONS[e].tradition)
            for e in sorted(EDITIONS)
            if self.embeds(e) and self.output("embed", e) and e in current
        }

    def index(self):
        if "index" not in self.stages:
            return False
        space = self.key()
        inputs = self.embedded()

        def work(run):
            self.db.execute("DELETE FROM inputs WHERE space!=?", (space,))
            self.db.execute("INSERT OR REPLACE INTO settings VALUES('space',?)", (space,))
            self.db.execute("INSERT OR REPLACE INTO settings VALUES('index_revision',?)", (str(run),))
            count = self.db.execute("SELECT count(DISTINCT entity) FROM inputs WHERE space=?", (space,)).fetchone()[0]
            return fingerprint(inputs), {"editions": len(inputs), "entities": count}

        return self.run(
            "index", "corpus", {"space": json.loads(space)}, inputs, work,
            upstream=[("embed", e) for e in EDITIONS],
        )

    def edges(self, stage, scope, params, inputs, build, upstream):
        def work(run):
            rows, stats = build()
            self.db.execute("DELETE FROM edges WHERE stage=? AND scope=?", (stage, scope))
            self.db.executemany(
                "INSERT INTO edges VALUES(?,?,?,?,?,?,?,?,?)", (r + (stage, scope, run) for r in rows)
            )
            output = fingerprint(sorted(r[:3] + (None if r[4] is None else round(r[4], 6),) for r in rows))
            return output, {"edges": len(rows), **stats}

        return self.run(stage, scope, params, inputs, work, upstream)

    def structure(self, edition):
        e = EDITIONS[edition]
        return self.edges(
            "structure", edition, {"method": "corpus-v2"},
            {"units": self.output("extract", edition), "spans": self.output("spans", edition),
             "work": e.work, "edition": e.edition},
            lambda: (graph.structure_edges(self.db, edition), {}),
            [("extract", edition), ("spans", edition)],
        )

    def align(self, key, members):
        members = [e for e in members if self.output("extract", e)]
        return self.edges(
            "align", key, {"rule": "same native reference"},
            {e: self.output("extract", e) for e in members},
            lambda: (graph.alignment_edges(self.db, members), {}),
            [("extract", e) for e in members],
        )

    def neighbors(self, kind):
        if "neighbors" not in self.stages:
            return False
        inputs = self.embedded()
        params = {"top": graph.NEIGHBORS, "space": json.loads(self.key()), "rule": "other tradition, other work",
                  "scoring": "float32 candidates, float64 rescoring, 9 decimals"}
        current = self.materialized.get(("neighbors", kind))
        before = None
        if current and not self.force and not self.dry_run:
            row = self.db.execute("SELECT params,inputs FROM runs WHERE id=?", (current["run"],)).fetchone()
            # Stored neighbors can only be patched when they were computed under the same parameters.
            if json.loads(row[0]) == json.loads(json.dumps(params)):
                before = json.loads(row[1])
        changed = {e for e in set(inputs) | set(before or {}) if (before or {}).get(e) != inputs.get(e)}
        # A large change is cheaper to rebuild than to patch.
        incremental = before is not None and len(changed) <= max(1, len(inputs) // 3)

        def build():
            index = Index(self.db)
            previous = None
            if incremental:
                previous = defaultdict(list)
                for r in self.db.execute(
                    "SELECT src,dst,score FROM edges WHERE stage='neighbors' AND scope=? ORDER BY src,score DESC,dst",
                    (kind,),
                ):
                    previous[r[0]].append((r[1], r[2]))
            rows, stats = graph.update_neighbors(self.db, index, kind, changed, previous)
            return rows, {**stats, "changed editions": len(changed) if incremental else "all"}

        return self.edges(
            "neighbors", kind, params, inputs, build, [("index", "corpus")] + [("embed", e) for e in EDITIONS],
        )

    # -- orchestration -----------------------------------------------------------------------

    def prune(self):
        """Remove editions no source defines any more, with everything derived from them."""
        gone = [r[0] for r in self.db.execute("SELECT id FROM editions") if r[0] not in EDITIONS]
        groups = {alignment(e) for e in EDITIONS.values()}
        orphans = [
            (r["stage"], r["scope"]) for r in self.db.execute("SELECT stage,scope FROM materializations")
            if r["stage"] == "align" and r["scope"] not in groups
        ]
        if (gone or orphans) and not self.dry_run:
            with self.db:
                for e in gone:
                    self.db.execute("DELETE FROM editions WHERE id=?", (e,))
                    self.db.execute("DELETE FROM inputs WHERE edition_id=?", (e,))
                    self.db.execute("DELETE FROM edges WHERE stage='structure' AND scope=?", (e,))
                    self.db.execute(
                        "DELETE FROM materializations WHERE scope=? AND stage IN ('extract','spans','embed','structure')", (e,)
                    )
                for stage, scope in orphans:
                    self.db.execute("DELETE FROM edges WHERE stage=? AND scope=?", (stage, scope))
                    self.db.execute("DELETE FROM materializations WHERE stage=? AND scope=?", (stage, scope))
        for e in gone:
            self.plan.append(("prune", e, "no source defines this edition"))
        for stage, scope in orphans:
            self.plan.append(("prune", f"{stage} {scope}", "no longer defined"))

    def execute(self):
        if len(self.selected) == len(EDITIONS):
            self.prune()
        for e in self.selected:
            self.extract(e)
        ready = [e for e in self.selected if e not in self.failed]
        for e in ready:
            self.spans(e)
        for e in ready:
            self.embed(e)
        self.index()
        for e in ready:
            self.structure(e)
        groups = defaultdict(list)
        for e, edition in EDITIONS.items():
            key = alignment(edition)
            if key:
                groups[key].append(e)
        for key, members in sorted(groups.items()):
            if set(members) & set(ready):
                self.align(key, members)
        for kind in KINDS:
            self.neighbors(kind)
        return self


def lineage(db, entity):
    """Every run behind one passage, span or edition, newest first within each stage."""

    def describe(run_id):
        r = db.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
        if not r:
            return None
        params = json.loads(r["params"])
        return {
            "run": r["id"], "stage": r["stage"], "scope": r["scope"], "started": r["started"],
            "finished": r["finished"], "params": params, "inputs": json.loads(r["inputs"]),
            "stats": json.loads(r["stats"] or "null"), "output": r["output"],
        }

    result = {"entity": entity, "runs": []}
    unit = db.execute("SELECT * FROM units WHERE id=?", (entity,)).fetchone()
    span = db.execute("SELECT * FROM spans WHERE id=?", (entity,)).fetchone()
    edition_id = (unit or span or {"edition_id": entity.removeprefix("edition/")})["edition_id"]
    edition = db.execute("SELECT * FROM editions WHERE id=?", (edition_id,)).fetchone()
    if not edition:
        raise KeyError(f"Unknown passage, span or edition: {entity}")
    result["edition"] = dict(edition)
    result["artifact"] = {"url": edition["url"], "sha256": edition["digest"], "path": str(artifact_path(edition["url"]))}
    runs = []
    if unit:
        runs.append(unit["run"])
    if span:
        runs += [edition["run"], span["run"]]
    if not unit and not span:
        runs += [r[0] for r in db.execute("SELECT run FROM materializations WHERE scope=?", (edition_id,))]
    space = db.execute("SELECT value FROM settings WHERE key='space'").fetchone()
    runs += [r[0] for r in db.execute(
        "SELECT DISTINCT run FROM inputs WHERE entity=? AND space=?", (entity, space[0] if space else ""))]
    runs += [r[0] for r in db.execute(
        "SELECT DISTINCT run FROM edges WHERE src=? OR dst=?", (entity, entity))]
    seen = set()
    for run in runs:
        if run and run not in seen:
            seen.add(run)
            result["runs"].append(describe(run))
    order = {s: n for n, s in enumerate(STAGES)}
    result["runs"].sort(key=lambda r: (order.get(r["stage"], 99), -r["run"]))
    return result
