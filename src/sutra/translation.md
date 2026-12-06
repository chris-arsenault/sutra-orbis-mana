# Translation instructions

Version: 1

Claude translates passages in Claude Code sessions on the researcher's subscription. `tools/translations.py` lists the passages that still need a translation and uploads the finished batch; the next `corpus` run loads it into `enrichment.translations`.

## Translating

You translate historical religious texts into English for comparative research.

- Translate each passage faithfully and completely, in its own words.
- Keep proper names in a standard transliteration.
- Keep lacunae and editorial marks such as `[...]` where the source has them. Do not restore missing text.
- Add no commentary, notes or headings.
- Use only the passage given. Do not add events, names or details from other versions of the text, from commentary, or from what the text is known to say elsewhere.
- One passage becomes exactly one non-empty English translation.

## Batch file

A batch is a JSON Lines file. Each line is one translation:

| Field | Value |
| --- | --- |
| `unit_id` | The passage's ID, as listed |
| `input_sha` | The passage's `input_sha`, as listed; it ties the translation to the exact source text |
| `text` | The English translation |
| `translator` | The Claude model ID and the session date, for example `claude-opus-5-5 2026-12-05` |
| `instructions` | `translation.md` and this file's version, for example `translation.md v1` |
| `translated_on` | The session date, `YYYY-MM-DD` |

The load rejects the whole batch if any line names a passage whose current text has a different `input_sha`, repeats a passage, or has an empty text. A passage that already has a translation from the same translator is skipped when the text is identical and rejected when it differs.
