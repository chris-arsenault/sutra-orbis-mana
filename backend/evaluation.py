"""Embedding-space controls that need no hand-made cases, and a cost projection.

Each pair is two editions of one work that share a native reference system: two English
translations, or an original-language witness and an English translation. For an evenly spread
sample of shared references, both sides are embedded in the space under test, and each passage
should find its own reference's counterpart among the sampled counterparts, in both directions.
Recovery measures whether a space carries meaning across translators and across languages, which
cross-tradition comparison depends on; it does not measure whether a match is interesting.

Paid calls record their token counts, which calibrate tokens per character by language for the
projection of what embedding the corpus would cost in each space.
"""

import statistics
from collections import defaultdict

import numpy as np

from .embedding import SPACES, Budget, text_vectors

PAIRS = [
    ("q-pick", "q-rod"),
    ("gen-jps", "gen-drc"),
    ("q-ar", "q-pick"),
    ("wlc-genesis", "gen-jps"),
    ("tr-matthew", "kjva-matthew"),
    ("mn-pli", "mn-en"),
    ("dn16-pli", "dn16-en"),
    ("ebl-4-XI-akk-Latn", "ebl-4-XI-en"),
]
SAMPLE = 300


def parallel_rows(db, a, b):
    return db.execute(
        """SELECT a.text atext,b.text btext,ea.language alang,eb.language blang FROM units a
        JOIN units b ON a.ref=b.ref JOIN editions ea ON ea.id=a.edition_id JOIN editions eb ON eb.id=b.edition_id
        WHERE a.edition_id=? AND b.edition_id=? AND length(trim(a.text))>0 AND length(trim(b.text))>0
        ORDER BY a.pos""",
        (a, b),
    ).fetchall()


def sample(rows, n=SAMPLE):
    return rows[:: max(1, len(rows) // n)][:n]


def recovery(left, right):
    """Rank of each row's own counterpart, querying in both directions."""
    scores = np.stack(left) @ np.stack(right).T
    diagonal = np.diag(scores)
    forward = 1 + np.sum(scores > diagonal[:, None], axis=1)
    backward = 1 + np.sum(scores.T > diagonal[:, None], axis=1)
    return np.concatenate([forward, backward])


def evaluate(db, names, spend_limit=None):
    budget = Budget(db, spend_limit)
    results = defaultdict(dict)
    for name in names:
        space = SPACES[name]
        for a, b in PAIRS:
            rows = sample(parallel_rows(db, a, b))
            if not rows:
                print(f"{name} {a}/{b}: no shared references")
                continue
            purpose = f"evaluate {a}/{b}"
            left = text_vectors(db, space, [r["atext"] for r in rows], budget, rows[0]["alang"], purpose)
            right = text_vectors(db, space, [r["btext"] for r in rows], budget, rows[0]["blang"], purpose)
            ranks = recovery(left, right)
            results[(a, b)][name] = (
                float(np.mean(ranks == 1)), float(np.mean(ranks <= 5)), float(np.mean(1 / ranks)), len(rows),
            )
    print("\nSame-reference recovery among the sampled counterparts, both directions")
    print(f"{'pair':34} {'n':>4} " + " ".join(f"{n:>24}" for n in names))
    print(f"{'':34} {'':>4} " + " ".join(f"{'top1  top5   MRR':>24}" for _ in names))
    for (a, b), by_space in results.items():
        n = next(iter(by_space.values()))[3]
        cells = [
            f"{by_space[s][0]:5.2f} {by_space[s][1]:5.2f} {by_space[s][2]:5.2f}" if s in by_space else "—"
            for s in names
        ]
        print(f"{a + ' / ' + b:34} {n:>4} " + " ".join(f"{c:>24}" for c in cells))
    if budget.spent:
        print(f"\nThis command spent ${budget.spent:.4f}")
    project(db, names)


def project(db, names):
    """Cost of embedding the corpus's units and windows in each paid space, by language."""
    chars = defaultdict(lambda: [0, 0])  # language -> unit chars, window chars
    for language, n in db.execute(
        """SELECT e.language,sum(length(u.text)) FROM units u JOIN editions e ON e.id=u.edition_id
        WHERE length(trim(u.text))>0 GROUP BY 1"""
    ):
        chars[language][0] = n
    for language, n in db.execute(
        """SELECT e.language,sum(length(u.text)) FROM spans s JOIN members m ON m.span=s.id
        JOIN units u ON u.id=m.unit JOIN editions e ON e.id=s.edition_id GROUP BY 1"""
    ):
        chars[language][1] = n
    for name in names:
        space = SPACES[name]
        if not space.price:
            continue
        measured = {
            language: tokens / count
            for language, tokens, count in db.execute(
                "SELECT language,sum(tokens),sum(chars) FROM spend WHERE space=? GROUP BY 1", (name,)
            )
            if count
        }
        fallback = statistics.median(measured.values()) if measured else None
        print(f"\n{name}: projected cost at ${space.price}/1M tokens (tokens per character measured from its calls)")
        print(f"{'language':10} {'tok/char':>8} {'unit Mtok':>10} {'window Mtok':>12} {'units $':>8} {'windows $':>10}")
        total = {"en": [0.0, 0.0], "all": [0.0, 0.0]}
        for language, (unit_chars, window_chars) in sorted(chars.items(), key=lambda kv: -kv[1][0]):
            ratio = measured.get(language)
            shown = f"{ratio:.3f}" if ratio else (f"~{fallback:.3f}" if fallback else "—")
            ratio = ratio or fallback or 0.3
            units, windows = unit_chars * ratio / 1e6, window_chars * ratio / 1e6
            cost = (units * space.price, windows * space.price)
            for scope in ("all",) + (("en",) if language == "en" else ()):
                total[scope][0] += cost[0]
                total[scope][1] += cost[1]
            print(f"{language:10} {shown:>8} {units:10.2f} {windows:12.2f} {cost[0]:8.2f} {cost[1]:10.2f}")
        for scope, (u, w) in total.items():
            print(f"{'total ' + scope:19} {'':10} {'':12} {u:8.2f} {w:10.2f}   units + windows ${u + w:.2f}")
