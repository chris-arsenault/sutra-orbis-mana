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
  entities   edition   participant chains (named entities and coreference) of an edition the
                       extractor reads, when it or an edition aligned with it is embedded
  threads    edition   compositions following one participant through the edition
  compose    edition   segments, hierarchy and resumptions of an embedded edition
  parallels  pair      calibrated local alignments between two embedded editions
  port       pair      a translation's threads carried onto its aligned original edition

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

import hashlib
from collections import OrderedDict
from pathlib import Path

from . import graph
from .corpus import artifact_path, digest, download
from .discovery import recipe as discovery
from .discovery.entities import threads as find_threads
from .discovery.port import port as port_composition
from .discovery.sequence import build as build_sequence
from .entities import Stanza, load as load_participants, participants as extract_participants
from .embedding import (Budget, Index, active, edition_inputs, edition_vectors, embed_missing, estimate, recipe,
                        space_key)
from .recording import Recorder, discard, outputs
from .sources import EDITIONS, SOURCE_OF, SOURCES, alignment, code_digest, windows
from .spans import edition_spans

STAGES = ("extract", "spans", "embed", "index", "structure", "align", "neighbors", "entities", "threads", "compose",
          "parallels", "port")
DISCOVERY = ("entities", "threads", "compose", "parallels", "port")
PARALLEL = "computed parallel"


def _digest(paths):
    h = hashlib.sha256()
    for path in sorted(paths):
        h.update(path.name.encode() + b"\0" + path.read_bytes())
    return h.hexdigest()


def discovery_digest():
    """sha256 over the discovery methods and the recording contract the discovery stages run."""
    here = Path(__file__).parent
    return _digest([*(here / "discovery").glob("*.py"), here / "recording.py", here / "research.py"])


def extraction_digest():
    """sha256 over the participant extraction and the recording contract."""
    here = Path(__file__).parent
    return _digest([here / "entities.py", here / "recording.py"])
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
                 spend_limit=None, space=None, extractor=None):
        self.db = db
        self.space = space or active()
        self.extractor = extractor or Stanza()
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
        self._sequences, self._index_of, self._positions = OrderedDict(), {}, {}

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

    def sequence(self, edition):
        """An embedded edition as a discovery sequence; its vectors come from the cache."""
        if edition not in self._sequences:
            if len(self._sequences) >= 6:
                self._sequences.popitem(last=False)
            units = [dict(r) for r in self.db.execute(
                "SELECT id,pos,section,text FROM units WHERE edition_id=? ORDER BY pos", (edition,))]
            vectors = edition_vectors(self.db, self.space, edition, self.budget, f"discovery {edition}")
            self._sequences[edition] = build_sequence(edition, units, vectors)
        self._sequences.move_to_end(edition)
        return self._sequences[edition]

    def replace(self, stage, scope, work):
        """Wrap a recorder-writing stage: the scope's previous run's outputs and edges go, the new
        run's are written and digested."""
        def run_(run):
            current = self.materialized.get((stage, scope))
            if current:
                discard(self.db, current["run"])
            self.db.execute("DELETE FROM edges WHERE stage=? AND scope=?", (stage, scope))
            stats = work(Recorder(self.db, run))
            recorded = outputs(self.db, run)
            return fingerprint(recorded), {**stats, **{t: len(r) for t, r in recorded.items() if r}}
        return run_

    def drop(self, stage, scope):
        """Remove a materialized scope with its outputs and edges."""
        current = self.materialized.pop((stage, scope), None)
        if current:
            discard(self.db, current["run"])
        self.db.execute("DELETE FROM edges WHERE stage=? AND scope=?", (stage, scope))
        self.db.execute("DELETE FROM materializations WHERE stage=? AND scope=?", (stage, scope))

    def texted(self, edition):
        return [r[0] for r in self.db.execute(
            "SELECT id FROM units WHERE edition_id=? AND trim(text)!='' ORDER BY pos", (edition,))]

    def participants(self, edition, units):
        """The edition's materialized participants indexed by `units`, or None without them."""
        current = self.materialized.get(("entities", edition))
        return load_participants(self.db, current["run"], edition, units) if current else None

    def readable(self, edition, embedded, counterparts):
        """Whether the entities stage covers an edition: the extractor reads its language, and the
        edition or one aligned with it is embedded, so its compositions can be vectorized."""
        return (EDITIONS[edition].language in self.extractor.languages
                and (edition in embedded or bool(counterparts.get(edition, set()) & set(embedded))))

    def entities(self, edition):
        """Participant chains and mentions of one edition."""
        params = {"extractor": self.extractor.descriptor(), "entities": discovery.ENTITIES, "code": extraction_digest()}

        def work(recorder):
            units = [dict(r) for r in self.db.execute(
                "SELECT id,section,text FROM units WHERE edition_id=? ORDER BY pos", (edition,))]
            chains, mentions, stats = extract_participants(units, self.extractor, discovery.ENTITIES["block_chars"])
            recorder.participants(edition, chains, mentions)
            return stats

        return self.run("entities", edition, params, {"units": self.output("extract", edition)},
                        self.replace("entities", edition, work), upstream=[("extract", edition)])

    def threads(self, edition):
        """Compositions following each sufficiently present participant through the edition."""
        if not self.output("entities", edition) and ("entities", edition) not in self.pending:
            return False
        params = {"threads": discovery.THREADS, "code": discovery_digest()}

        def work(recorder):
            units = self.texted(edition)
            found = find_threads(self.participants(edition, units), discovery.THREADS)
            discovery.record_threads(recorder, edition, units, found)
            return {"units": len(units), "threads": len(found)}

        return self.run("threads", edition, params,
                        {"units": self.output("extract", edition), "entities": self.output("entities", edition)},
                        self.replace("threads", edition, work), upstream=[("extract", edition), ("entities", edition)])

    def compose(self, edition, embedded):
        """Segments, hierarchy and resumption candidates of one embedded edition, with its
        participants as continuity evidence where they were extracted."""
        if edition not in embedded:
            return False
        params = {"segment": discovery.SEGMENT, "compose": discovery.COMPOSE, "resume": discovery.RESUME,
                  "code": discovery_digest()}

        def work(recorder):
            seq = self.sequence(edition)
            result = discovery.intrinsic(seq, participants=self.participants(edition, seq.units))
            discovery.record_intrinsic(recorder, seq, result, discovery.SEGMENT["method"])
            return {"units": len(seq), "segments": len(result.segments), "top nodes": len(result.tops),
                    "resumptions": len(result.resumptions), "continuity": result.continuity}

        inputs = {"units": self.output("extract", edition), "vectors": embedded[edition],
                  "entities": self.output("entities", edition)}
        return self.run("compose", edition, params, inputs, self.replace("compose", edition, work),
                        upstream=[("extract", edition), ("embed", edition), ("entities", edition)])

    def sources(self, edition, origins):
        """A translation's materialized compositions with any of these origins, as (key, origins,
        members, {gap index: evidence})."""
        runs = [self.materialized[(stage, edition)]["run"] for stage in ("threads", "compose")
                if (stage, edition) in self.materialized]
        out = []
        for run in runs:
            for row in self.db.execute("SELECT id,key,origins,gaps FROM compositions WHERE run=? ORDER BY first,last",
                                       (run,)):
                kinds = json.loads(row["origins"])
                if not set(kinds) & set(origins):
                    continue
                members = [r[0] for r in self.db.execute(
                    "SELECT unit FROM composition_members WHERE run=? AND composition=? ORDER BY pos", (run, row["id"]))]
                index = {u: i for i, u in enumerate(members)}
                gaps = {index[g["after"]]: g["evidence"] for g in json.loads(row["gaps"])}
                out.append((row["key"], kinds, members, gaps))
        return out

    def port(self, translations, counterparts, selected):
        """Carry each translation's threads onto every edition in another language aligned with it
        by native reference. Pairs touching a selected edition run; pairs whose translation no
        longer qualifies are removed."""
        if "port" not in self.stages:
            return False
        scopes = {f"{t}>{o}": (t, o) for t in translations for o in sorted(counterparts.get(t, ()))
                  if EDITIONS.get(o) and EDITIONS[o].language != EDITIONS[t].language}
        gone = [s for (stage, s) in list(self.materialized) if stage == "port" and s not in scopes]
        if gone and not self.dry_run:
            with self.db:
                for scope in gone:
                    self.drop("port", scope)
        self.plan += [("prune", f"port {s}", "the translation no longer qualifies") for s in gone]
        params = {"port": discovery.PORT, "code": discovery_digest()}
        ran = False
        for scope, (t, o) in sorted(scopes.items()):
            if not ({t, o} & selected) or not any(self.output(s, t) or (s, t) in self.pending
                                                   for s in ("threads", "compose")):
                continue

            def work(recorder, t=t, o=o):
                mapping = graph.aligned_units(self.db, t, o)
                aligned = {u for targets in mapping.values() for u in targets}
                texted = [tuple(r) for r in self.db.execute(
                    "SELECT pos,id FROM units WHERE edition_id=? AND trim(text)!='' ORDER BY pos", (o,))]
                ported = skipped = 0
                for key, kinds, members, gaps in self.sources(t, discovery.PORT["origins"]):
                    found = port_composition(members, gaps, mapping, aligned, texted, discovery.PORT["min_coverage"])
                    if found is None:
                        skipped += 1
                        continue
                    discovery.record_port(recorder, o, key, t, kinds, found)
                    ported += 1
                return {"ported": ported, "below coverage": skipped, "aligned units": len(mapping)}

            key = alignment(EDITIONS[t])
            inputs = {"threads": self.output("threads", t), "compose": self.output("compose", t),
                      "align": self.output("align", key) if key else None, "original": self.output("extract", o)}
            ran |= self.run("port", scope, params, inputs, self.replace("port", scope, work),
                            upstream=[("threads", t), ("compose", t), ("align", key), ("extract", o)])
        return ran

    def anchor_pairs(self):
        """Neighbor edges between units and windows of two editions, grouped by edition pair, as
        (left entity, right entity, score) with the pair's editions in sorted order."""
        rows = self.db.execute("""SELECT e.src,e.dst,e.score,coalesce(us.edition_id,ss.edition_id),
            coalesce(ud.edition_id,sd.edition_id) FROM edges e
            LEFT JOIN units us ON us.id=e.src LEFT JOIN spans ss ON ss.id=e.src
            LEFT JOIN units ud ON ud.id=e.dst LEFT JOIN spans sd ON sd.id=e.dst
            WHERE e.stage='neighbors'""")
        pairs = defaultdict(list)
        for src, dst, score, a, b in rows:
            if a and b and a != b:
                pairs[(a, b) if a < b else (b, a)].append((src, dst, score) if a < b else (dst, src, score))
        return pairs

    def points(self, seq, entity):
        """A unit's index in its sequence, or the middle unit of a window."""
        if entity.startswith("window/") and entity not in self._index_of:
            members = [r[0] for r in self.db.execute("SELECT unit FROM members WHERE span=? ORDER BY pos", (entity,))]
            self._index_of[entity] = members[len(members) // 2] if members else entity
        unit = self._index_of.get(entity, entity)
        position = self._positions.setdefault(seq.edition, {u: i for i, u in enumerate(seq.units)})
        return position.get(unit)

    def parallels(self, embedded):
        """Calibrated local alignments between editions whose units are each other's neighbors."""
        if "parallels" not in self.stages:
            return False
        if self.dry_run and self.upstream_pending(("neighbors", "unit"), ("neighbors", "window")):
            self.plan.append(("parallels", "pairs", "upstream will rerun"))
            return True
        params = {"align": discovery.ALIGN, "code": discovery_digest()}
        candidates = {
            pair: sorted(anchors) for pair, anchors in self.anchor_pairs().items()
            if len(anchors) >= discovery.ALIGN["min_anchors"] and all(e in embedded for e in pair)
        }
        scopes = {f"{a}~{b}": (a, b) for a, b in candidates}
        gone = [s for (stage, s) in self.materialized if stage == "parallels" and s not in scopes]
        if gone and not self.dry_run:
            with self.db:
                for scope in gone:
                    self.drop("parallels", scope)
        self.plan += [("prune", f"parallels {s}", "the pair no longer has enough anchors") for s in gone]
        ran = False
        for scope, (a, b) in sorted(scopes.items()):
            anchors = candidates[(a, b)]

            def work(recorder, a=a, b=b, anchors=anchors, scope=scope):
                left, right = self.sequence(a), self.sequence(b)
                points = [(i, j, s) for i, j, s in ((self.points(left, x), self.points(right, y), s) for x, y, s in anchors)
                          if i is not None and j is not None]
                found = discovery.comparative(left, right, points)
                edges = []
                for f in found:
                    aid, lc, rc = discovery.record_alignment(recorder, left, right, f, "smith-waterman")
                    if f["discovery"]:
                        evidence = {"run": recorder.run, "alignment": aid, "raw": round(f["score"], 4),
                                    "pairs": len(f["pairs"]), "left_coverage": round(f["left_coverage"], 4),
                                    "right_coverage": round(f["right_coverage"], 4), "p": f["p"]}
                        edges.append((recorder.key(lc), recorder.key(rc), PARALLEL, json.dumps(evidence),
                                      round(f["normalized"], 6), "smith-waterman", "parallels", scope, recorder.run))
                self.db.executemany("INSERT OR IGNORE INTO edges VALUES(?,?,?,?,?,?,?,?,?)", edges)
                return {"anchors": len(points), "alignments": len(found), "discoveries": len(edges)}

            ran |= self.run("parallels", scope, params,
                            {"left": embedded[a], "right": embedded[b], "anchors": fingerprint(anchors)},
                            self.replace("parallels", scope, work),
                            upstream=[("neighbors", "unit"), ("neighbors", "window"), ("embed", a), ("embed", b)])
        return ran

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
                    for stage, scope in list(self.materialized):
                        if stage in DISCOVERY and e in scope.replace("~", ">").split(">"):
                            self.drop(stage, scope)
                    self.db.execute(
                        "DELETE FROM materializations WHERE scope=? AND stage IN ('extract','spans','embed','structure')",
                        (e,),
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
        if set(DISCOVERY) & set(self.stages):
            embedded = self.embedded()
            counterparts = graph.counterparts(self.db)
            readable = [e for e in EDITIONS if self.readable(e, embedded, counterparts)]
            for e in readable:
                if e in ready:
                    self.entities(e)
            for e in readable:
                if e in ready:
                    self.threads(e)
            for e in ready:
                self.compose(e, embedded)
            self.parallels(embedded)
            self.port(readable, counterparts, set(ready))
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
    computed = None
    if entity.startswith("composition/"):
        from .compositions import locate

        computed = locate(db, entity)
    edition_id = (unit or span or {"edition_id": computed[2] if computed else entity.removeprefix("edition/")})["edition_id"]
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
    if computed:
        runs += [edition["run"], computed[0]]
    elif not unit and not span:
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
