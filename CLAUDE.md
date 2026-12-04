# Sutra Orbis Mana

## Constraints

Keep the corpus, embedding requests, database and UI on the local research system. Preserve the rights, source citations and native boundaries of every edition. A computed similarity edge carries the method and evidence for the comparison.

## Project

The application finds and presents computed comparisons between historical religious passages across traditions. The researcher can trace each result back to the source edition. Comparisons are computed, not hand-labelled: do not add curated narratives, theme tags or event labels.

| Location | Responsibility |
| --- | --- |
| `backend/sources/<source>.py`, `source.py`, `parsers/` | One file per upstream source: editions, pinned artifacts, extraction and cleaning rules, inventory, windows, alignment |
| `backend/pipeline.py`, `corpus.py`, `coverage.py` | Staged builds scoped by source, edition and stage; run lineage; SQLite schema; verification |
| `backend/spans.py` | Editorial boundaries, mechanical windows and range membership |
| `backend/embedding.py`, `research.py`, `graph.py` | Versioned vectors, comparison methods and typed adjacency |
| `backend/server.py`, `frontend/src/` | Loopback API, local source artifacts and React research views |
| `backend/evaluation.py` | Embedding-space controls: cross-translation reference recovery, original-language probe |

The source edition owns reference numbering. Align editions only where their reference systems correspond. Structural, alignment and computed edges have distinct types. For commands, read the local setup and evaluation sections in [README.md](README.md).
