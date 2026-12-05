import json
import unittest
from dataclasses import replace
from unittest.mock import patch

from .editions import parse, sha256
from .sources import EDITIONS

GENESIS = {"books": [{"name": "Genesis", "chapters": [
    {"chapter": 1, "verses": [{"verse": n, "text": f"Verse {n}"} for n in range(1, 9)]},
    {"chapter": 2, "verses": [{"verse": 1, "text": "Next chapter"}]},
]}]}


class ParseTests(unittest.TestCase):
    def parse(self, raw, edition=None):
        with (
            patch.dict("sutra.sources.scrollmapper_bible.COLLECTIONS", JPS=["Genesis"]),
            patch.dict(EDITIONS, {"gen-jps": edition or EDITIONS["gen-jps"]}),
        ):
            return parse("gen-jps", raw)

    def test_rows_keep_native_order_references_and_artifact(self):
        raw = json.dumps(GENESIS).encode()
        parsed = self.parse(raw)
        self.assertEqual([u["ref"] for u in parsed.units][:3], ["1:1", "1:2", "1:3"])
        self.assertEqual([u["pos"] for u in parsed.units], list(range(9)))
        self.assertEqual(parsed.units[0]["input_sha"], sha256("Verse 1"))
        self.assertEqual(parsed.edition["artifact_sha256"], sha256(raw))
        self.assertEqual((parsed.edition["units"], parsed.edition["sections"]), (9, 2))
        self.assertEqual(parsed.edition["rights"], EDITIONS["gen-jps"].rights)

    def test_windows_hold_consecutive_units_of_one_section(self):
        parsed = self.parse(json.dumps(GENESIS).encode())
        members = {}
        for m in parsed.members:
            members.setdefault(m["window_id"], []).append(m["unit_id"])
        self.assertTrue(all(len({u.split("/")[1].split(":")[0] for u in units}) == 1 for units in members.values()))
        first = parsed.windows[0]
        self.assertEqual(first["text"], "\n".join(f"Verse {n}" for n in range(1, 7)))
        self.assertEqual(first["input_sha"], sha256(first["text"]))

    def test_pinned_checksum_mismatch_fails(self):
        with self.assertRaisesRegex(ValueError, "pinned"):
            self.parse(json.dumps(GENESIS).encode(), replace(EDITIONS["gen-jps"], sha256="0" * 64))


if __name__ == "__main__":
    unittest.main()
