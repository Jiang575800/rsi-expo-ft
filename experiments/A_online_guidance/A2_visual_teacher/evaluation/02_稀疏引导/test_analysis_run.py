"""只用本地模拟轨迹检查报告分母、成对聚类和未完成批次。"""

import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import analysis_run as report
import sparse as s
from test_sparse import Base, Env, Teacher


class ReportTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)
        quiet = redirect_stdout(StringIO())
        quiet.__enter__()
        self.addCleanup(quiet.__exit__, None, None, None)

    def test_partial_and_ledger(self):
        args = Base, None, Env, Teacher(), self.out, 142
        with self.assertRaises(InterruptedError):
            s.run_full(*args, before_episode=lambda e: e["completed"] < 3)
        rows = [{"call": 1, "status": "pending"}, {"call": 1, "status": "failed"},
                {"call": 2, "status": "pending"}]
        (self.out / "Sol请求.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
        result = report.write_report(self.out)
        row = next(r for r in result["进度"] if r["批次"] == "full-142")
        self.assertEqual(row["已落盘局"], 3)
        self.assertIn("未完成", row["状态"])
        self.assertEqual(result["接口"]["待核对"], 1)
        self.assertEqual(result["确认"]["整任务"], [])
        self.assertEqual(result, json.loads((self.out / "稀疏实验报告.json").read_bytes()))

    def test_locked_pilot_early_extension(self):
        args = Base, None, lambda: Env(240, 155), Teacher({36: 100, **dict.fromkeys(range(14), 85)}), self.out
        s.run_full(*args, 42, pilot=True)
        s.run_early(*args, 342)
        s.run_early(*args, 642)
        result = report.write_report(self.out)
        pilot, = result["先导"]["整任务"]
        self.assertEqual(pilot["每组局数"], 2)
        self.assertIsNone(pilot["比较"]["CA"]["区间"])
        self.assertEqual(pilot["持续抬升"]["50"], {"A": 0, "C": 1})
        self.assertEqual(result["确认"]["整任务"], [])
        self.assertEqual(result["确认"]["等步数"][0]["分组"]["C"]["首条"], 155)
        self.assertEqual(result["扩展"]["等步数"][0]["种子"], 642)
        text = (self.out / "稀疏实验报告.md").read_text()
        self.assertIn("工程先导", text)
        self.assertIn("等步数采集", text)

    def test_bootstrap_preserves_seed_and_donor(self):
        chosen = dict.fromkeys((x for x, y in s.PAIRS), 115)
        args = Base, None, lambda: Env(None, 155), Teacher(chosen), self.out
        for seed in (142, 242, 742):
            s.run_full(*args, seed)
        result = report.write_report(self.out)
        first, _, combined = result["确认"]["整任务"]
        self.assertEqual(combined["每组局数"], 60)
        self.assertEqual(combined["种子"], [142, 242])
        self.assertEqual(combined["比较"]["CA"]["聚类数"], 30)
        self.assertEqual(combined["比较"]["CB"]["聚类数"], 15)
        self.assertEqual(combined["比较"]["CB"]["区间"], [0.0, 0.0])
        self.assertEqual(first["比较"]["CA"]["区间"], combined["比较"]["CA"]["区间"])
        self.assertEqual(combined["比较"]["CA"]["净救回"], 30)
        self.assertEqual(result["扩展"]["整任务"][0]["种子"], [742])
        (self.out / "full-242/episodes/0001-A.json").unlink()
        again = report.write_report(self.out)
        self.assertEqual(len(again["确认"]["整任务"]), 1)
        self.assertIn("未通过", next(r["状态"] for r in again["进度"] if r["批次"] == "full-242"))


if __name__ == "__main__":
    unittest.main()
