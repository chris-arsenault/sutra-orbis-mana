"""EVAL-01: does a discovery run find useful parallels? An evaluation module.

Reads the alignments or candidates of the discovery run whose MLflow run ID is `run`, and the
evaluation-only judgments whose subject is "<left key>~<right key>". Judgments given in
`judgments` (dicts of subject, verdict, rationale, evidence, source) are recorded first. Reports
how many results have a judgment, precision among the judged in rank order, and graded nDCG, with
the judged denominators. Only the evaluate job can read judgments; discovery modules cannot."""

from ..discovery import metrics
from ..recording import ContractError

EXPERIMENT = "EVAL-01"
ROLE = "evaluation"
PARAMS = {"run": None, "positive": ["parallel"], "gains": {"parallel": 2, "partial": 1}, "k": [5, 10, 20],
          "judgments": []}


def check(ctx):
    if not isinstance(ctx.params["run"], str) or not ctx.params["run"]:
        raise ContractError('Name the discovery run by its MLflow run ID: {"run": "RUN_ID"}')
    ctx.results(ctx.params["run"])


def run(ctx):
    for judgment in ctx.params["judgments"]:
        ctx.judge(**judgment)
    verdicts = {}
    for j in ctx.judgments():
        verdicts[j["subject"]] = j["verdict"]
    ranked = [subject for subject, _ in ctx.results(ctx.params["run"])]
    judged = [s for s in ranked if s in verdicts]
    gains = {s: ctx.params["gains"].get(verdicts[s], 0) for s in judged}
    ctx.metric("results", len(ranked))
    ctx.metric("judged", len(judged))
    for k in ctx.params["k"]:
        top = [s for s in judged[:k]]
        ctx.metric(f"precision_judged@{k}", round(sum(verdicts[s] in ctx.params["positive"] for s in top) / len(top), 4)
                   if top else None)
        ctx.metric(f"ndcg_judged@{k}", round(metrics.ndcg(judged, gains, k), 4) if gains else None)
