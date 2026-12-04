"""Local database and pinned source artifacts. Source rules live in backend/sources."""

import hashlib
import os
import sqlite3
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("SUTRA_DATA", ROOT / ".local"))


def connect(path=None):
    DATA.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path or DATA / "corpus.sqlite3", timeout=60)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    db.execute("PRAGMA journal_mode=WAL")
    db.executescript(SCHEMA)
    if "key" not in {r[1] for r in db.execute("PRAGMA table_info(compositions)")}:
        # Compositions recorded before stable keys existed get theirs from their members.
        from .recording import composition_key

        with db:
            db.execute("ALTER TABLE compositions ADD COLUMN key TEXT")
            for run, cid, edition in db.execute("SELECT run,id,edition_id FROM compositions").fetchall():
                units = [r[0] for r in db.execute(
                    "SELECT unit FROM composition_members WHERE run=? AND composition=? ORDER BY pos", (run, cid))]
                db.execute("UPDATE compositions SET key=? WHERE run=? AND id=?", (composition_key(edition, units), run, cid))
    if "ranking" not in {r[1] for r in db.execute("PRAGMA table_info(candidates)")}:
        # One query may have a ranked list per target edition or view; the key names the list.
        with db:
            db.execute("ALTER TABLE candidates RENAME TO candidates_before_ranking")
            db.executescript(SCHEMA)
            db.execute("""INSERT INTO candidates(run,query,ranking,rank,target,scores)
                SELECT run,query,'',rank,target,scores FROM candidates_before_ranking""")
            db.execute("DROP TABLE candidates_before_ranking")
    if "layer" not in {r[1] for r in db.execute("PRAGMA table_info(mentions)")}:
        # Mentions may point into a unit's translation rather than its native text.
        with db:
            db.execute("ALTER TABLE mentions ADD COLUMN layer TEXT NOT NULL DEFAULT 'native'")
    if db.execute("SELECT 1 FROM sqlite_master WHERE name='readings'").fetchone() and not db.execute(
            "SELECT 1 FROM readings LIMIT 1").fetchone():
        # Model readings were replaced by computed analyses before any were recorded.
        with db:
            db.execute("DROP TABLE readings")
    db.executescript(INDEXES)
    return db


# Every derived row names the run that produced it. A run records the stage, its scope, the
# parameters and input digests it was computed from, an output digest and its dates.
SCHEMA = """
CREATE TABLE IF NOT EXISTS runs(id INTEGER PRIMARY KEY, stage TEXT NOT NULL, scope TEXT NOT NULL,
 fingerprint TEXT NOT NULL, output TEXT, params TEXT NOT NULL, inputs TEXT NOT NULL, stats TEXT,
 started TEXT NOT NULL, finished TEXT);
CREATE INDEX IF NOT EXISTS runs_by_scope ON runs(stage,scope,id);
CREATE TABLE IF NOT EXISTS materializations(stage TEXT, scope TEXT, run INTEGER NOT NULL REFERENCES runs,
 fingerprint TEXT NOT NULL, output TEXT NOT NULL, PRIMARY KEY(stage,scope));
CREATE TABLE IF NOT EXISTS editions(
 id TEXT PRIMARY KEY, work TEXT, tradition TEXT, edition TEXT, language TEXT, status TEXT,
 rights TEXT, url TEXT, digest TEXT, source TEXT, family TEXT, run INTEGER REFERENCES runs);
CREATE TABLE IF NOT EXISTS units(
 id TEXT PRIMARY KEY, edition_id TEXT REFERENCES editions ON DELETE CASCADE,
 pos INTEGER, section TEXT, ref TEXT, text TEXT, run INTEGER REFERENCES runs,
 UNIQUE(edition_id,pos), UNIQUE(edition_id,ref));
CREATE TABLE IF NOT EXISTS attempts(edition_id TEXT PRIMARY KEY, error TEXT, at TEXT);
CREATE TABLE IF NOT EXISTS spans(id TEXT PRIMARY KEY, edition_id TEXT REFERENCES editions ON DELETE CASCADE,
 title TEXT, kind TEXT, note TEXT, run INTEGER REFERENCES runs);
CREATE INDEX IF NOT EXISTS spans_by_edition ON spans(edition_id,kind);
CREATE TABLE IF NOT EXISTS members(span TEXT REFERENCES spans ON DELETE CASCADE,
 unit TEXT REFERENCES units ON DELETE CASCADE, pos INTEGER, PRIMARY KEY(span,pos), UNIQUE(span,unit));
CREATE INDEX IF NOT EXISTS by_unit ON members(unit);
CREATE INDEX IF NOT EXISTS unit_section ON units(edition_id,section,pos);
CREATE TABLE IF NOT EXISTS locators(unit TEXT PRIMARY KEY REFERENCES units ON DELETE CASCADE, details TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS source_inventory(
 edition_id TEXT PRIMARY KEY REFERENCES editions ON DELETE CASCADE, records INTEGER NOT NULL,
 readable INTEGER NOT NULL, sections INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS vectors(space TEXT, digest TEXT, data BLOB, PRIMARY KEY(space,digest));
CREATE TABLE IF NOT EXISTS inputs(space TEXT, entity TEXT, part INTEGER, start INTEGER, stop INTEGER,
 digest TEXT, edition_id TEXT, run INTEGER REFERENCES runs,
 PRIMARY KEY(space,entity,part), FOREIGN KEY(space,digest) REFERENCES vectors);
CREATE INDEX IF NOT EXISTS inputs_by_edition ON inputs(space,edition_id);
CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY,value TEXT);
CREATE TABLE IF NOT EXISTS edges(src TEXT,dst TEXT,kind TEXT,evidence TEXT,score REAL,method TEXT,
 stage TEXT, scope TEXT, run INTEGER REFERENCES runs, PRIMARY KEY(src,dst,kind));
CREATE INDEX IF NOT EXISTS incoming ON edges(dst,kind);
CREATE INDEX IF NOT EXISTS edges_by_scope ON edges(stage,scope);
CREATE TABLE IF NOT EXISTS comparisons(run INTEGER PRIMARY KEY REFERENCES runs, left_id TEXT NOT NULL,
 left_end TEXT, right_id TEXT NOT NULL, scores TEXT NOT NULL, pairs TEXT NOT NULL, members TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS compositions(run INTEGER NOT NULL REFERENCES runs, id INTEGER NOT NULL,
 edition_id TEXT NOT NULL, scale TEXT, first INTEGER NOT NULL, last INTEGER NOT NULL,
 origins TEXT NOT NULL, gaps TEXT NOT NULL, evidence TEXT NOT NULL, key TEXT, PRIMARY KEY(run,id));
CREATE TABLE IF NOT EXISTS composition_members(run INTEGER NOT NULL, composition INTEGER NOT NULL,
 pos INTEGER NOT NULL, unit TEXT NOT NULL, PRIMARY KEY(run,composition,pos));
CREATE TABLE IF NOT EXISTS containment(run INTEGER NOT NULL, parent INTEGER NOT NULL, child INTEGER NOT NULL,
 PRIMARY KEY(run,parent,child));
CREATE TABLE IF NOT EXISTS alignments(run INTEGER NOT NULL REFERENCES runs, id INTEGER NOT NULL,
 left_edition TEXT NOT NULL, right_edition TEXT NOT NULL, left_composition INTEGER, right_composition INTEGER,
 raw REAL, normalized REAL, left_coverage REAL, right_coverage REAL, evidence TEXT NOT NULL,
 PRIMARY KEY(run,id));
CREATE TABLE IF NOT EXISTS alignment_pairs(run INTEGER NOT NULL, alignment INTEGER NOT NULL, pos INTEGER NOT NULL,
 left_unit TEXT NOT NULL, right_unit TEXT NOT NULL, score REAL, PRIMARY KEY(run,alignment,pos));
CREATE TABLE IF NOT EXISTS candidates(run INTEGER NOT NULL REFERENCES runs, query TEXT NOT NULL,
 ranking TEXT NOT NULL DEFAULT '', rank INTEGER NOT NULL, target TEXT NOT NULL, scores TEXT NOT NULL,
 PRIMARY KEY(run,query,ranking,rank));
CREATE TABLE IF NOT EXISTS chains(run INTEGER NOT NULL REFERENCES runs, edition_id TEXT NOT NULL, id INTEGER NOT NULL,
 label TEXT NOT NULL, type TEXT, mentions INTEGER NOT NULL, units INTEGER NOT NULL, evidence TEXT NOT NULL,
 PRIMARY KEY(run,edition_id,id));
CREATE TABLE IF NOT EXISTS mentions(run INTEGER NOT NULL REFERENCES runs, edition_id TEXT NOT NULL, unit TEXT NOT NULL,
 start INTEGER NOT NULL, stop INTEGER NOT NULL, chain INTEGER NOT NULL, text TEXT NOT NULL, type TEXT,
 layer TEXT NOT NULL DEFAULT 'native', PRIMARY KEY(run,unit,start,stop,chain));
CREATE TABLE IF NOT EXISTS translations(run INTEGER NOT NULL REFERENCES runs, edition_id TEXT NOT NULL,
 unit TEXT NOT NULL, text TEXT NOT NULL, PRIMARY KEY(run,unit));
CREATE TABLE IF NOT EXISTS events(run INTEGER NOT NULL REFERENCES runs, edition_id TEXT NOT NULL, id INTEGER NOT NULL,
 unit TEXT NOT NULL, start INTEGER NOT NULL, stop INTEGER NOT NULL, lemma TEXT NOT NULL, text TEXT NOT NULL,
 layer TEXT NOT NULL, features TEXT NOT NULL, args TEXT NOT NULL, links TEXT NOT NULL, PRIMARY KEY(run,edition_id,id));
CREATE TABLE IF NOT EXISTS event_slots(run INTEGER NOT NULL REFERENCES runs, lemma TEXT NOT NULL, role TEXT NOT NULL,
 count INTEGER NOT NULL, PRIMARY KEY(run,lemma,role));
CREATE TABLE IF NOT EXISTS event_pairs(run INTEGER NOT NULL REFERENCES runs, a_lemma TEXT NOT NULL, a_role TEXT NOT NULL,
 b_lemma TEXT NOT NULL, b_role TEXT NOT NULL, count INTEGER NOT NULL, before INTEGER NOT NULL,
 PRIMARY KEY(run,a_lemma,a_role,b_lemma,b_role));
CREATE TABLE IF NOT EXISTS schemas(run INTEGER NOT NULL REFERENCES runs, id INTEGER NOT NULL, slots TEXT NOT NULL,
 score REAL NOT NULL, evidence TEXT NOT NULL, PRIMARY KEY(run,id));
CREATE TABLE IF NOT EXISTS analyses(run INTEGER NOT NULL REFERENCES runs, subject TEXT NOT NULL, task TEXT NOT NULL,
 output TEXT NOT NULL, PRIMARY KEY(run,subject,task));
CREATE TABLE IF NOT EXISTS generations(key TEXT PRIMARY KEY, generator TEXT NOT NULL, task TEXT NOT NULL,
 output TEXT NOT NULL, prompt_tokens INTEGER, completion_tokens INTEGER, usd REAL, at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS judgments(id INTEGER PRIMARY KEY, subject TEXT NOT NULL, verdict TEXT NOT NULL,
 rationale TEXT NOT NULL, evidence TEXT NOT NULL, source TEXT NOT NULL, run INTEGER REFERENCES runs, at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS spend(at TEXT NOT NULL, space TEXT NOT NULL, language TEXT, texts INTEGER NOT NULL,
 chars INTEGER NOT NULL, tokens INTEGER NOT NULL, usd REAL NOT NULL, purpose TEXT NOT NULL);
"""

INDEXES = """
CREATE INDEX IF NOT EXISTS compositions_by_key ON compositions(key,run);
CREATE INDEX IF NOT EXISTS compositions_by_edition ON compositions(run,edition_id,first);
CREATE INDEX IF NOT EXISTS composition_units ON composition_members(unit,run);
CREATE INDEX IF NOT EXISTS alignments_by_edition ON alignments(left_edition,right_edition,run);
CREATE INDEX IF NOT EXISTS mentions_by_unit ON mentions(unit,run);
CREATE INDEX IF NOT EXISTS mentions_by_chain ON mentions(run,edition_id,chain);
CREATE INDEX IF NOT EXISTS translations_by_unit ON translations(unit,run);
CREATE INDEX IF NOT EXISTS events_by_unit ON events(unit,run);
CREATE INDEX IF NOT EXISTS analyses_by_subject ON analyses(subject,run);
"""


def digest(data):
    return hashlib.sha256(data).hexdigest()


def artifact_path(url):
    return DATA / "sources" / digest(url.encode())


_recent = {}


def download(url, expected=""):
    """Cached artifact bytes. The last few artifacts stay in memory for multi-edition sources."""
    if url in _recent:
        return _recent[url]
    path = artifact_path(url)
    path.parent.mkdir(exist_ok=True, parents=True)
    body = path.read_bytes() if path.exists() else None
    if body is None or (expected and digest(body) != expected):
        with urlopen(
            Request(url, headers={"User-Agent": "SutraOrbisMana/1.0 (local scholarly text reader)"}),
            timeout=90,
        ) as response:
            body = response.read()
        if expected and digest(body) != expected:
            raise ValueError("Source bytes differ from the pinned edition checksum")
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            tmp.write(body)
        os.replace(tmp.name, path)
    if len(_recent) >= 4:
        _recent.pop(next(iter(_recent)))
    _recent[url] = body
    return body
