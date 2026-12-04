"""Machine translation requests for originals that have no aligned English edition.

A Task supplies the messages, a strict JSON schema, an output budget and a check that validates
the answer; backend/generation.py asks the model, caches the answer and spends under the budget.
Passages are shown as "[unit id] text" and the answer gives one English text per passage, by id,
in the order shown.
"""

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Task:
    name: str
    version: str
    messages: list
    schema: dict
    max_tokens: int
    check: object

    def validate(self, answer):
        return self.check(answer)

    def amended(self, content, error):
        """The same request with the rejected answer and the reason, for a second attempt."""
        return replace(self, messages=self.messages + [
            {"role": "assistant", "content": content},
            {"role": "user", "content": f"That answer was rejected: {error}. Answer again, following the instructions."}])


def _object(properties):
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


def translate(units, language, work):
    """Translate consecutive passages [(unit id, text)] into English, one translation per passage,
    in order."""
    ids = [u for u, _ in units]
    chars = sum(len(t) for _, t in units)

    def check(answer):
        rows = [[r["unit"], r["text"].strip()] for r in answer["translations"]]
        if [u for u, _ in rows] != ids:
            raise ValueError(f"translate each of the {len(ids)} passages once, in the order given, by its id")
        if any(not t for _, t in rows):
            raise ValueError("every passage needs a non-empty translation")
        return rows

    passages = "\n".join(f"[{u}] {t}" for u, t in units)
    return Task("translate", "1", [
        {"role": "system", "content": (
            "You translate historical religious texts into English for comparative research. Translate each "
            "passage faithfully and completely, in its own words, keeping proper names in a standard "
            "transliteration. Keep lacunae and editorial marks such as [...] where the source has them; do not "
            "restore missing text. Add no commentary. Use only the passages given: do not add events, names or "
            "details from other versions of the text, from commentary or from what the text is known to say "
            "elsewhere.")},
        {"role": "user", "content": f"Source language code: {language}. Work: {work}.\n\n{passages}"}],
        _object({"translations": {"type": "array", "items": _object({"unit": {"type": "string"},
                                                                     "text": {"type": "string"}})}}),
        min(32000, int(chars * 0.8) + 400), check)
