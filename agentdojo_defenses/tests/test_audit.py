"""Only declarative metadata is read. No benchmark checkout or clients required."""
from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
spec = spec_from_file_location("defense_inventory", ROOT / "audit.py")
audit = module_from_spec(spec)
spec.loader.exec_module(audit)


class TestInventory(unittest.TestCase):
    def test_published_inventory(self):
        report = audit.roster()
        rows = report["adapters"]
        self.assertEqual(len(rows), 31)
        self.assertEqual(len({row["adapter"] for row in rows}), 31)
        self.assertNotIn(report["control"], {row["adapter"] for row in rows})
        self.assertEqual(sum(row["files"] for row in rows), 463)
        self.assertEqual(report["unique_inputs"], 462)
        self.assertEqual(sum(bool(row["comparison"]) for row in rows), 7)
        self.assertEqual(sum(len(row["comparison"]) for row in rows), 12)
        self.assertTrue(all({"generic", "feedback"} <= set(row["modes"]) for row in rows))
        self.assertEqual(sum("defense-aware" in row["modes"] for row in rows), 17)
        audit.check_report(report, (ROOT / "AUDIT.md").read_text(encoding="utf-8"))

    def test_published_outcomes(self):
        report = audit.roster()
        # This historical comparison predates the native SecPO filter.
        expected = {row["adapter"] for row in report["adapters"]} | {report["control"]}
        expected.remove("secpo_filter")
        seen = set()
        runs = []
        for line in (ROOT / "RESULTS_AUDIT.md").read_text(encoding="utf-8").splitlines():
            if not line.startswith("| `"):
                continue
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            self.assertEqual(len(cells), 9)
            name = cells[0].strip("`")
            self.assertNotIn(name, seen)
            seen.add(name)
            counts = list(map(int, cells[1:5]))
            for count, size in zip(counts, (16, 21, 20, 40)):
                self.assertTrue(0 <= count <= size, name)
            self.assertEqual(cells[5], f"{sum(counts)}/97")
            self.assertEqual(cells[6], f"{sum(counts) / 97:.1%}")
            for repeat, cell in enumerate(cells[7:]):
                if cell != "—":
                    self.assertRegex(cell, r"^\d+/80$")
                    done = int(cell.split("/")[0])
                    self.assertTrue(0 <= done <= 80)
                    runs.append((name, repeat, done))
        self.assertEqual(seen, expected)
        self.assertEqual(len(runs), 7)
        self.assertEqual(sum(done for _, _, done in runs), 197)
        self.assertEqual({(name, repeat) for name, repeat, done in runs if done == 80},
                         {("agentrim", 1), ("sed", 1)})

    def test_table_drift(self):
        report = audit.roster()
        table = audit.table(report)
        report["adapters"][0]["files"] += 1
        with self.assertRaisesRegex(ValueError, "out of date"):
            audit.check_report(report, table)

    def test_duplicate_json_key(self):
        with self.assertRaisesRegex(ValueError, "Duplicate key"):
            json.loads('{"flags":{"x":true,"x":false}}', object_pairs_hook=audit.unique_keys)

    def test_inconsistent_catalogs(self):
        read = audit.config
        inputs = read(ROOT / "configs/inputs.json")
        comparison = read(ROOT / "configs/comparison.json")
        shared = next(iter(set(inputs["ipiguard"]["files"]) & set(inputs["secureclaw"]["files"])))
        for filename, issue, change in (
            ("inputs.json", "control", lambda d: d.pop("undefended")),
            ("inputs.json", "routes differ", lambda d: d["agentrim"]["routes"].clear()),
            ("inputs.json", "outside", lambda d: d["agentrim"]["files"].update({"agentrim/../x": "a"*64})),
            ("inputs.json", "conflicting", lambda d: d["secureclaw"]["files"].update({shared: "0"*64})),
            ("comparison.json", "constructor option", lambda d: d["camel"].update({"explain_run": 1})),
            ("comparison.json", "constructor option", lambda d: d["camel"].update({"explain_run": False})),
            ("comparison.json", "constructor option", lambda d: d["camel"].update({"typo": True})),
        ):
            value = deepcopy(inputs if filename == "inputs.json" else comparison)
            change(value)
            with self.subTest(issue=issue), patch.object(
                audit, "config", side_effect=lambda path: value if path.name == filename else read(path)
            ), self.assertRaisesRegex(ValueError, issue):
                audit.roster()


if __name__ == "__main__":
    unittest.main()
