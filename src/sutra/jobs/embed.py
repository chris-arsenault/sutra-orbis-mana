"""Embed the passages of the selected editions that have no vector yet (enrichment.embeddings).

Only editions in the model's languages are embedded. The task first estimates the tokens and cost
of every missing text. With --max-usd 0 (the default) it reports the estimate and spends nothing;
otherwise it fails before any request if the estimate exceeds --max-usd or the daily limit
(sutra/embedder.py).
"""

from .. import lake
from ..embedder import MODEL, SPACES, open_embedder
from ..embedding import SpendRefused
from .common import arguments, spark


def main():
    args = arguments(("--max-usd", {"type": float, "default": 0.0}))
    session = spark()
    languages = SPACES[MODEL].languages
    chosen = lake.quoted(args.editions)
    texts = [r.text for r in session.sql(f"""
        SELECT DISTINCT u.text FROM {args.catalog}.silver.units u
        JOIN {args.catalog}.silver.editions e ON e.id = u.edition_id
        WHERE u.edition_id IN ({chosen}) AND e.language IN ({lake.quoted(languages)}) AND trim(u.text) <> ''
    """).collect()]
    embedder = open_embedder(session, args.catalog, args.max_usd, args.job_run_id)
    missing, cost = embedder.missing(texts)
    print(f"{len(texts)} distinct texts in {', '.join(languages)}; {len(missing)} missing, "
          f"about ${cost:.4f} on {MODEL} (max ${args.max_usd:.2f})", flush=True)
    if not missing or not args.max_usd:
        return
    try:
        embedder.vectors(list(missing.values()))
    except SpendRefused as refused:
        raise SystemExit(f"Not embedded: {refused}") from None
    print(f"embedded {len(missing)} texts for ${embedder.budget.spent:.4f}", flush=True)


if __name__ == "__main__":
    main()
