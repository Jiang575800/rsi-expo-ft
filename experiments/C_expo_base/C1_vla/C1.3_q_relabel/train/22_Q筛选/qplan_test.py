"""仅内存与临时目录，模拟固定池的晋级与否证。"""

from qplan import Plan, code, gate, screen, read, save, PRE, PRIOR, now
import time, tempfile, unittest
from pathlib import Path


class Case(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.r = r = Path(tmp.name)
        (r / "queue").mkdir()
        (r / "receipts").mkdir()
        save(
            r / "budget.json",
            {"final": time.time() + 235000, "end": time.time() + 250000},
        )
        self.p = p = Plan(r)
        p.results = {}

    def fill(self, seed, n, mat):
        for a, values in mat.items():
            k = code(a, seed, n)
            self.p.done[k] = {"name": k}
            self.p.results[k] = {str(step): v for step, v in values.items()}

    def test_cut(self):
        self.assertEqual(
            [screen(10, i, 10) for i in (7, 8, 11, 12)],
            ["否定", "试探", "试探", "复核"],
        )
        self.assertFalse(gate([(10, 20, 10), (20, 20, 19)], (11, 12, 11)))
        self.assertFalse(gate([(10, 13, 11), (10, 13, 11)], (11, 12, 11)))
        self.assertFalse(gate([(10, 15, 11), (10, 13, 11)], (13, 12, 11)))
        self.assertTrue(gate([(10, 15, 11), (10, 13, 11)], (12, 12, 11)))

    def test_good(self):
        p = self.p
        self.fill(42, 130, {"B": {130: 10}, "R": {130: 11}, "L": {130: 13}})
        p.verify_rule("L", "R")
        p.verify_rule("L", "R")
        self.assertEqual([q.name for q in p.q.iterdir()], ["100_B_142_520.json"])
        for seed, n in [(142, 520), (242, 260)]:
            self.fill(
                seed,
                n,
                {a: {260: i, 520: i} for a, i in zip(("B", "L", "R"), (10, 15, 11))},
            )
        p.verify_rule("L", "R")
        self.assertFalse((p.dir / "待受扰_L.json").exists())
        p.done["009_branch"] = {}
        p.verify_rule("L", "R")
        self.assertTrue((p.dir / "待受扰_L.json").exists())

    def test_border(self):
        p = self.p
        self.fill(42, 130, {"B": {130: 10}, "R": {130: 11}, "L": {130: 12}})
        self.fill(
            142,
            520,
            {a: {260: i, 520: i} for a, i in zip(("B", "L", "R"), (10, 15, 15))},
        )
        self.assertIs(p.verify_rule("L", "R"), False)
        self.assertFalse(list(p.q.glob("*.json")))

    def test_budget(self):
        p = self.p
        p.left = 9000
        self.assertFalse(p.group(("B", "L", "R", "H"), 42, 130, "检查预算"))
        self.assertFalse(list(p.q.glob("*.json")))

    def test_screen(self):
        p = self.p
        p.group(("B", "L", "R", "H"), 42, 130, "测试")
        self.assertEqual(read(p.q / "100_B_42_130.json")["requires"], PRE)
        self.fill(42, 130, {"B": {130: 11}})
        p.group(("B", "L", "R", "H"), 42, 130, "测试")
        self.assertEqual(read(p.q / "100_L_42_130.json")["requires"], PRE + PRIOR[:2])


if __name__ == "__main__":
    unittest.main()
