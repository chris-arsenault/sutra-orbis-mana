import json
import mimetypes
import sqlite3
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qsl, unquote, urlsplit

from . import compositions
from .comparisons import diff, saved_compare
from .corpus import DATA, ROOT, artifact_path, connect
from .embedding import current_index
from .graph import neighborhood
from .pipeline import lineage
from .research import retrieve, selection
from .sources import EDITIONS, SOURCE_OF, SOURCES


def rows(cursor):
    return list(map(dict, cursor))


def catalog(db):
    editions = rows(
        db.execute("""SELECT e.*, count(u.id) AS total,
        count(CASE WHEN length(trim(u.text, char(9)||char(10)||char(13)||' '))>0 THEN 1 END) AS readable,
        count(i.entity) AS indexed, si.records AS expected, si.readable AS expected_readable
        FROM editions e LEFT JOIN source_inventory si ON si.edition_id=e.id
        LEFT JOIN units u ON u.edition_id=e.id
        LEFT JOIN inputs i ON i.entity=u.id AND i.part=0 AND i.space=(SELECT value FROM settings WHERE key='space')
        GROUP BY e.id ORDER BY e.tradition,e.work,e.edition""")
    )
    present = {e["id"] for e in editions}
    for ed in editions:
        source = SOURCES.get(SOURCE_OF.get(ed["id"], ""))
        ed["facsimile"] = bool(getattr(source, "FACSIMILE", False))
    roster = json.loads((ROOT / "docs/corpus/traditions.dataset.json").read_text())[
        "items"
    ]
    return {
        "editions": editions,
        "roster": [
            {
                "tradition": item["Tradition"],
                "families": item["Corpus candidates"],
                "notes": item["Coverage notes"],
                "structure": item["Source structure"],
            }
            for item in roster
        ],
        "missing": [
            {"work": s.work, "edition": s.edition, "tradition": s.tradition}
            for s in EDITIONS.values()
            if s.id not in present
        ],
        "gaps": [g for source in SOURCES.values() for g in getattr(source, "GAPS", ())],
        "failures": rows(db.execute("SELECT * FROM attempts")),
    }


def api(db, path, q):
    key, end = q.get("id", ""), q.get("end")
    if path == "/api/catalog":
        return catalog(db)
    if path == "/api/sections":
        return rows(
            db.execute(
                """SELECT section,min(pos) AS first,max(pos) AS last,
            max(id=?) AS focused FROM units WHERE edition_id=? GROUP BY section ORDER BY first""",
                (q.get("focus", ""), q["edition"]),
            )
        )
    if path == "/api/units":
        if "section" in q:
            return rows(
                db.execute(
                    "SELECT * FROM units WHERE edition_id=? AND section=? ORDER BY pos",
                    (q["edition"], q["section"]),
                )
            )
        return rows(
            db.execute(
                "SELECT * FROM units WHERE edition_id=? ORDER BY pos", (q["edition"],)
            )
        )
    if path == "/api/search":
        return rows(
            db.execute(
                """SELECT u.*,e.work,e.edition FROM units u JOIN editions e ON e.id=u.edition_id
            WHERE (instr(lower(u.text),lower(:q)) OR instr(lower(e.work||' '||u.ref),lower(:q)))
            AND (:edition='' OR u.edition_id=:edition) ORDER BY e.work,e.edition,u.pos LIMIT 51 OFFSET :skip""",
                {
                    "q": q["q"],
                    "edition": q.get("edition", ""),
                    "skip": max(0, int(q.get("offset", 0))),
                },
            )
        )
    if path == "/api/selection":
        return selection(db, key, end)
    if path == "/api/inputs":
        return rows(
            db.execute(
                """SELECT part,start,stop,digest,space FROM inputs
            JOIN settings ON settings.key='space' AND settings.value=inputs.space
            WHERE entity=? ORDER BY part""",
                (key,),
            )
        )
    if path == "/api/graph":
        return neighborhood(db, key, max(0, int(q.get("offset", 0))))
    if path == "/api/matches":
        return retrieve(
            db,
            current_index(db),
            key,
            end,
            q.get("kind", "window"),
            q.get("method", "multi"),
            q,
        )
    if path == "/api/compositions":
        return compositions.containing(db, q["unit"])
    if path == "/api/participants":
        return compositions.participants(db, q["unit"])
    if path == "/api/events":
        return compositions.events(db, q["unit"])
    if path == "/api/translations":
        return compositions.translations(db, q["edition"], q.get("section"))
    if path == "/api/composition":
        return compositions.describe(db, key)
    if path == "/api/alignment":
        return compositions.alignment(db, int(q["run"]), int(q["alignment"]))
    if path == "/api/lineage":
        return lineage(db, key)
    if path == "/api/diff":
        return diff(db, int(q["before"]), int(q["after"]))
    raise KeyError("Unknown API route")


def save_comparison(q):
    """Comparisons are recorded as dated runs, so this route writes."""
    with closing(connect()) as db:
        return saved_compare(db, current_index(db), q.get("id", ""), q.get("end"), q["other"])


class Handler(BaseHTTPRequestHandler):
    def send_bytes(self, status, content, mime):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        route = urlsplit(self.path)
        path, q = unquote(route.path), dict(parse_qsl(route.query))
        try:
            if path.startswith("/api/") or path == "/source":
                uri = (DATA / "corpus.sqlite3").resolve().as_uri() + "?mode=ro"
                with closing(sqlite3.connect(uri, uri=True)) as db:
                    db.row_factory = sqlite3.Row
                    db.execute("BEGIN")
                    if path == "/source":
                        row = db.execute(
                            "SELECT url FROM editions WHERE id=?", (q["edition"],)
                        ).fetchone()
                        if not row:
                            raise KeyError("Unknown source edition")
                        self.send_bytes(
                            200,
                            artifact_path(row[0]).read_bytes(),
                            next(
                                (
                                    mime
                                    for ext, mime in {
                                        ".tgz": "application/gzip",
                                        ".zip": "application/zip",
                                        ".pdf": "application/pdf",
                                        ".epub": "application/epub+zip",
                                    }.items()
                                    if row[0].endswith(ext)
                                ),
                                "text/plain; charset=utf-8",
                            ),
                        )
                        return
                    payload = save_comparison(q) if path == "/api/compare" else api(db, path, q)
                self.send_bytes(
                    200,
                    json.dumps(payload, allow_nan=False).encode(),
                    "application/json",
                )
                return
            root = (ROOT / "frontend/dist").resolve()
            file = (root / (path.lstrip("/") or "index.html")).resolve()
            if root not in file.parents or not file.is_file():
                raise KeyError("File unavailable. Build the frontend with pnpm build.")
            self.send_bytes(
                200,
                file.read_bytes(),
                mimetypes.guess_type(file)[0] or "application/octet-stream",
            )
        except (BrokenPipeError, ConnectionResetError):
            pass
        except (KeyError, ValueError, sqlite3.Error, FileNotFoundError) as error:
            status = (
                400
                if isinstance(error, ValueError)
                else 404
                if isinstance(error, KeyError)
                else 503
            )
            self.send_bytes(
                status, json.dumps({"error": str(error)}).encode(), "application/json"
            )


def serve(port):
    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as http:
        print(f"Research library at http://127.0.0.1:{http.server_port}", flush=True)
        http.serve_forever()
