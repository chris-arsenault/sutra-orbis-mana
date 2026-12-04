"""Text generation through OpenRouter: model readings of source passages under the spend guard.

A generator is one model under fixed settings. A task (backend/discovery/readings.py) supplies the
messages, a JSON schema for the answer, an output budget and a validation that checks every cited
unit. The generator's descriptor, the task's name and version and its messages key a cache in
`generations`, so an identical request is paid once. An answer that fails the schema or the
validation is asked again once; a second failure raises.

Every paid call passes the Budget in backend/embedding.py first, with an upper-bound estimate, and
is recorded in `spend` at the cost OpenRouter reports.
"""

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from .corpus import digest
from .embedding import SpendRefused


class GenerationError(ValueError):
    pass


class OpenRouterChat:
    """A chat model through OpenRouter, billed per input and output token."""

    URL = "https://openrouter.ai/api/v1/chat/completions"

    def __init__(self, name, model, input_price, output_price, workers=4):
        self.name, self.model = name, model
        self.input_price, self.output_price, self.workers = input_price, output_price, workers

    def descriptor(self):
        return {"provider": "openrouter", "model": self.model, "temperature": 0}

    def estimate(self, task):
        """Upper bound in USD: about three characters per input token, the whole output budget."""
        chars = sum(len(m["content"]) for m in task.messages)
        return (chars / 3 * self.input_price + task.max_tokens * self.output_price) / 1e6

    def complete(self, task):
        """(answer text, usage with prompt_tokens, completion_tokens and cost in USD)."""
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise SpendRefused("OPENROUTER_API_KEY is not set. Run paid commands through with-cred --.")
        body = {"model": self.model, "messages": task.messages, "temperature": 0, "max_tokens": task.max_tokens,
                "response_format": {"type": "json_schema",
                                    "json_schema": {"name": task.name, "strict": True, "schema": task.schema}},
                "usage": {"include": True}}
        request = Request(self.URL, data=json.dumps(body).encode(),
                          headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        for attempt in range(6):
            try:
                with urlopen(request, timeout=600) as response:
                    data = json.load(response)
                break
            except HTTPError as error:
                if error.code not in (408, 429, 500, 502, 503, 504) or attempt == 5:
                    raise
                time.sleep(2 ** attempt)
        usage = data.get("usage") or {}
        if usage.get("cost") is None:
            usage["cost"] = (usage.get("prompt_tokens", 0) * self.input_price
                             + usage.get("completion_tokens", 0) * self.output_price) / 1e6
        return data["choices"][0]["message"]["content"], usage


GENERATORS = {
    g.name: g
    for g in (
        # USD per 1M tokens on OpenRouter, 2026-12-04; both take JSON-schema structured output.
        OpenRouterChat("haiku-5.5", "anthropic/claude-haiku-5.5", 0.10, 0.50),
        OpenRouterChat("sonnet-5.5", "anthropic/claude-sonnet-5.5", 2.00, 10.00),
    )
}
DEFAULT = "haiku-5.5"


def generator(spec):
    """A generator by registry name."""
    if spec not in GENERATORS:
        raise KeyError(f"Unknown generator {spec}; generators: {', '.join(sorted(GENERATORS))}")
    return GENERATORS[spec]


def generator_key(g):
    return json.dumps(g.descriptor(), sort_keys=True)


def _key(g, task):
    return digest(json.dumps([g.descriptor(), task.name, task.version, task.messages, task.schema],
                             sort_keys=True, ensure_ascii=False).encode())


def generate_many(db, g, tasks, budget, purpose):
    """Validated outputs of `tasks` in order. Cached answers are reused; the rest are asked in
    batches of the generator's workers, each batch allowed by the budget before it is sent."""
    keys = [_key(g, t) for t in tasks]
    out, asking = [None] * len(tasks), {}
    for i, key in enumerate(keys):
        row = db.execute("SELECT output FROM generations WHERE key=?", (key,)).fetchone()
        if row:
            out[i] = json.loads(row[0])
        else:
            asking[i] = tasks[i]
    for attempt in range(2):
        retry, pending = {}, sorted(asking)
        for start in range(0, len(pending), g.workers):
            batch = pending[start:start + g.workers]
            budget.check(sum(g.estimate(asking[i]) for i in batch),
                         f"{purpose}: {len(batch)} {asking[batch[0]].name} requests on {g.name}")
            with ThreadPoolExecutor(max(1, len(batch))) as pool:
                answers = list(pool.map(lambda i: g.complete(asking[i]), batch))
            for i, (content, usage) in zip(batch, answers):
                task = asking[i]
                budget.spend(g.name, None, 1, sum(len(m["content"]) for m in task.messages),
                             usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0), usage["cost"], purpose)
                try:
                    output = task.validate(json.loads(content))
                except (ValueError, KeyError, TypeError) as error:
                    if attempt:
                        raise GenerationError(f"{task.name} answer failed validation twice: {error}") from error
                    # The second request shows the model its answer and what was wrong with it.
                    retry[i] = task.amended(content, str(error))
                    continue
                with db:
                    db.execute("INSERT OR REPLACE INTO generations VALUES(?,?,?,?,?,?,?,?)",
                               (keys[i], g.name, task.name, json.dumps(output, ensure_ascii=False),
                                usage.get("prompt_tokens"), usage.get("completion_tokens"), usage["cost"],
                                datetime.now(timezone.utc).isoformat(timespec="seconds")))
                out[i] = output
        asking = retry
        if not asking:
            break
    return out


def uncached(db, g, tasks):
    """The tasks a generator has not answered yet, for cost estimates."""
    return [t for t in tasks if not db.execute("SELECT 1 FROM generations WHERE key=?", (_key(g, t),)).fetchone()]
