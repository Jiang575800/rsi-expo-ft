"""任务 1 视觉教师逐局日志的复核测试。"""

import json
import unittest

import sol


class SolTests(unittest.TestCase):
    def setUp(self):
        self.groups = json.loads((sol.HERE / "累计成功输入.json").read_text(encoding="utf-8"))["分组"]

    def test_first_success_boundary(self):
        rows = self.groups["仅在线"]
        self.assertEqual(sol.prefix(rows, 445)["成功局"], 0)
        self.assertEqual(sol.prefix(rows, 445)["未完局已用步"], 195)
        self.assertEqual(sol.prefix(rows, 446)["成功局"], 1)
        self.assertEqual(sol.prefix(rows, 446)["未完局已用步"], 0)

    def test_budget_cut_excluded_from_full_episodes(self):
        for name, tail in zip(sol.GROUPS.values(), (99, 135, 189, 140)):
            rows = self.groups[name]
            point = sol.prefix(rows, sol.CAP)
            self.assertEqual(point["完整局"], len(rows) - 1)
            self.assertEqual(point["未完局已用步"], tail)

    def test_real_trajectory_results(self):
        report = sol.analyze(self.groups)
        self.assertTrue(all(t > 0 for t in report["仅在线较双关第k条成功增耗控制步"]))
        for name, expected in zip(sol.GROUPS.values(), ([4, 8, 9], [3, 3, 9], [3, 3, 4], [2, 2, 2])):
            runs = report["分组"][name]["预算"]
            self.assertEqual([runs[k]["成功局"] for k in ("2200", "5000", "10000")], expected)
            self.assertEqual(runs["2200"]["已完成外层更新"], 0)

    def test_reject_malformed_data(self):
        for field, error in (("step", 199), ("complete", False), ("success", False)):
            rows = self.groups["双关"].copy()
            rows[0] = {**rows[0], field: error}
            with self.assertRaises(ValueError):
                sol.check_rows(rows)
        self.groups["仅在线"][0]["init_id"] += 1
        with self.assertRaises(ValueError):
            sol.analyze(self.groups)


if __name__ == "__main__":
    unittest.main()
