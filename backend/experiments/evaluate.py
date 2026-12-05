"""EVAL-01: does a discovery run find useful parallels? An evaluation module.

Reads the alignments or candidates of the discovery run named by `run`, and the evaluation-only
judgments whose subject is "<left key>~<right key>". Reports how many results have a judgment,
precision among the judged in rank order, and graded nDCG, with the judged denominators. Only
this evaluation role can read judgments; discovery modules cannot."""

import json

from ..discovery import metrics

EXPERIMENT = "EVAL-01"
ROLE = "evaluation"
PARAMS = {"run": None, "positive": ["parallel"], "gains": {"parallel": 2, "partial": 1}, "k": [5, 10, 20],
          "judgments": []}


def results(ctx, run):
    """(subject, score) of the run's alignments, else candidates, best first."""
    if isinstance(run, str):
        return ctx.databricks_results(run)
    db = ctx._db
    rows = db.execute("""SELECT l.key||'~'||r.key, a.normalized FROM alignments a
        JOIN compositions l ON l.run=a.run AND l.id=a.left_composition
        JOIN compositions r ON r.run=a.run AND r.id=a.right_composition
        WHERE a.run=? ORDER BY a.normalized DESC""", (run,)).fetchall()
    if rows:
        return [tuple(r) for r in rows]
    return [(f"{q}~{t}", json.loads(s).get("fused", -rank)) for q, rank, t, s in db.execute(
        "SELECT query,rank,target,scores FROM candidates WHERE run=? ORDER BY rank,query,ranking", (run,))]


def run(ctx):
    if ctx.params["run"] is None:
        raise ValueError('Name the discovery run with --set run=N or --set run=\"DATABRICKS_RUN_KEY\"')
    for judgment in ctx.params["judgments"]:
        ctx.judge(**judgment)
    verdicts = {}
    for j in ctx.judgments():
        verdicts[j["subject"]] = j["verdict"]
    ranked = [subject for subject, _ in results(ctx, ctx.params["run"])]
    judged = [s for s in ranked if s in verdicts]
    gains = {s: ctx.params["gains"].get(verdicts[s], 0) for s in judged}
    ctx.metric("results", len(ranked))
    ctx.metric("judged", len(judged))
    for k in ctx.params["k"]:
        top = [s for s in judged[:k]]
        ctx.metric(f"precision_judged@{k}", round(sum(verdicts[s] in ctx.params["positive"] for s in top) / len(top), 4)
                   if top else None)
        ctx.metric(f"ndcg_judged@{k}", round(metrics.ndcg(judged, gains, k), 4) if gains else None)
