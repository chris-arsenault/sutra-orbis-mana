"""Passage and span retrieval in one versioned embedding space."""

from collections import defaultdict
from heapq import nsmallest
from itertools import batched
import json

import numpy as np

from .embedding import normalize
from .spans import parts


def ordered_pairs(matrix):
    """Maximum-weight increasing one-to-one alignment; skipping a unit contributes zero."""
    n, m = matrix.shape
    scores = np.zeros((n + 1, m + 1))
    for i in range(n):
        for j in range(m):
            scores[i + 1, j + 1] = max(
                scores[i, j] + matrix[i, j], scores[i, j + 1], scores[i + 1, j]
            )
    pairs = []
    i, j = n, m
    while i and j:
        if scores[i, j] == scores[i - 1, j - 1] + matrix[i - 1, j - 1]:
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif scores[i, j] == scores[i - 1, j]:
            i -= 1
        else:
            j -= 1
    return pairs[::-1]


def representations(index, rows, entity):
    rows = [r for r in rows if r["text"].strip()]
    if not rows:
        raise ValueError("This source reference contains no text in this edition.")
    try:
        units = np.stack([index.vectors[r["id"]] for r in rows])
    except KeyError as exc:
        raise ValueError(
            "This edition is not in the semantic index. Browse aligned witnesses in the graph."
        ) from exc
    pooled = normalize(units.mean(axis=0))
    return (
        units,
        pooled,
        index.vectors.get(entity) if entity not in index.multipart else None,
    )


def metrics(left, right):
    a, mean_a, whole_a = left
    b, mean_b, whole_b = right
    matrix = np.clip(a @ b.T, -1, 1)
    pairs = ordered_pairs(matrix)
    # All units affect coverage. A perfect one-line match cannot cover a long passage.
    coverage = (float(matrix.max(axis=0).mean()) + float(matrix.max(axis=1).mean())) / 2
    ordered = 2 * sum(float(matrix[i, j]) for i, j in pairs) / (len(a) + len(b))
    whole = (
        float(whole_a @ whole_b)
        if whole_a is not None and whole_b is not None
        else None
    )
    pooled = float(mean_a @ mean_b)
    return (
        {
            "pooled": pooled,
            "whole": whole,
            "multi": coverage,
            "ordered": ordered,
            "sequence": sequence_score(matrix),
        },
        pairs,
        matrix,
    )


def sequence_score(matrix):
    """Monotone warping over both complete spans. Diagonal steps consume one unit from each side."""
    n, m = matrix.shape
    previous = np.full(m + 1, -np.inf)
    previous[0] = 0
    for row in matrix:
        current = np.full(m + 1, -np.inf)
        for j, similarity in enumerate(row, 1):
            current[j] = max(
                previous[j - 1] + 2 * similarity,
                previous[j] + similarity,
                current[j - 1] + similarity,
            )
        previous = current
    return float(previous[-1] / (n + m))


def candidates(db, index, kind, filters, source):
    if kind == "unit":
        table, fields, where = "units", "x.ref AS title", ""
    elif kind == "window":
        table, fields, where = "spans", "x.title", " AND x.kind=:kind"
    else:
        raise ValueError("Unknown result type.")
    args = {"kind": kind, "space": index.space}
    for field in ("tradition", "work", "language", "edition"):
        value = filters.get(field)
        column = "id" if field == "edition" else field
        if value:
            where += f" AND e.{column}=:{field}"
            args[field] = value
    if filters.get("scope") == "cross":
        where += " AND e.tradition!=:tradition_src"
        args["tradition_src"] = source["tradition"]
    if filters.get("works") != "all":
        where += " AND e.work!=:work_src"
        args["work_src"] = source["work"]
    return db.execute(
        f"""SELECT x.id,x.edition_id,{fields},e.tradition,e.work,e.edition FROM {table} x
        JOIN editions e ON e.id=x.edition_id
        WHERE e.id IN (SELECT DISTINCT edition_id FROM inputs WHERE space=:space) {where} ORDER BY x.id""",
        args,
    )


def edition_for(db, rows):
    return dict(
        db.execute(
            "SELECT * FROM editions WHERE id=?", (rows[0]["edition_id"],)
        ).fetchone()
    )


def batch_scores(left, vectors, method):
    """Score equal-length candidates together, preserving both complete sequences."""
    if method == "pooled":
        means = vectors.mean(axis=1)
        lengths = np.linalg.norm(means, axis=1)
        return (means @ left[1]) / lengths
    # One product covers every target unit in the batch.
    n = len(left[0])
    batch, m, dimension = vectors.shape
    similarities = np.clip(
        (left[0] @ vectors.reshape(batch * m, dimension).T).reshape(n, batch, m), -1, 1
    )
    if method == "multi":
        return (
            similarities.max(axis=0).mean(axis=1)
            + similarities.max(axis=2).mean(axis=0)
        ) / 2
    sequence = method == "sequence"
    previous = np.full((m + 1, batch), -np.inf if sequence else 0.0, dtype=np.float64)
    previous[0] = 0
    for values in similarities:
        current = np.empty_like(previous)
        current[0] = -np.inf if sequence else 0.0
        for j, score in enumerate(values.T, 1):
            diagonal = previous[j - 1] + score * (2 if sequence else 1)
            skip = np.maximum(previous[j], current[j - 1])
            current[j] = np.maximum(diagonal, skip + score if sequence else skip)
        previous = current
    return previous[-1] * (1 if sequence else 2) / (n + m)


def ranked_batches(db, index, entity, original, left, kind, method, filters, source):
    best = []
    def order(hit):
        return -hit["score"],hit["id"]
    for batch in batched(candidates(db, index, kind, filters, source), 256):
        grouped = defaultdict(list)
        for item in batch:
            key = item["id"]
            if key == entity or key not in index.vectors:
                continue
            members = index.members.get(key, (key,))
            if original.intersection(members):
                continue
            if method == "whole":
                if key not in index.multipart:
                    grouped[1].append((item, [key]))
            else:
                available = [m for m in members if m in index.vectors]
                if available:
                    grouped[len(available)].append((item, available))
        for group in grouped.values():
            vectors = np.stack(
                [index.vectors[m] for _, members in group for m in members]
            ).reshape(len(group), len(group[0][1]), -1)
            scores = (
                (vectors[:, 0] @ left[2])
                if method == "whole"
                else batch_scores(left, vectors, method)
            )
            best.extend({**dict(item),"score":float(score)} for (item,_),score in zip(group,scores))
            best=nsmallest(24,best,key=order)
    return best


def retrieve(db, index, entity, end, kind, method, filters):
    rows = parts(db, entity, end)
    source = edition_for(db, rows)
    left = representations(index, rows, None if end and end != entity else entity)
    if method not in ("pooled", "whole", "multi", "ordered", "sequence"):
        raise ValueError("Unknown comparison method.")
    if method == "whole" and left[2] is None:
        raise ValueError(
            "Whole-text vectors are indexed for native units and windows. Select a window or use another method for a custom range."
        )
    original = {r["id"] for r in rows}
    return ranked_batches(
        db, index, entity, original, left, kind, method, filters, source
    )


def selection(db, key, end=None):
    rows = parts(db, key, end)
    for unit in rows:
        extra = db.execute(
            "SELECT details FROM locators WHERE unit=?", (unit["id"],)
        ).fetchone()
        if extra:
            unit["locator"] = json.loads(extra[0])
    span = db.execute("SELECT * FROM spans WHERE id=?", (key,)).fetchone()
    composition = None
    if key.startswith("composition/"):
        from .compositions import describe

        composition = describe(db, key)
    return {
        "id": key,
        "edition": edition_for(db, rows),
        "units": rows,
        "span": dict(span) if span else None,
        "composition": composition,
    }


def compare(db, index, key, end, other):
    a, b = selection(db, key, end), selection(db, other)
    a_text = [r for r in a["units"] if r["text"].strip()]
    b_text = [r for r in b["units"] if r["text"].strip()]
    if (
        not a_text
        or not b_text
        or any(r["id"] not in index.vectors for r in a_text + b_text)
    ):
        return {"left": a, "right": b, "scores": {}, "pairs": [], "space": index.space}
    left = representations(index, a_text, None if end and end != key else key)
    right = representations(index, b_text, other)
    result, pairs, matrix = metrics(left, right)
    evidence = [
        {
            "left": a_text[i]["id"],
            "right": b_text[j]["id"],
            "score": float(matrix[i, j]),
        }
        for i, j in pairs
    ]
    return {
        "left": a,
        "right": b,
        "scores": result,
        "pairs": evidence,
        "space": index.space,
    }
