"""纯 CPU 构造结果，核对触发、长令、任务宏平均和布局区间。"""

import json
import tempfile
import unittest
from pathlib import Path

from stage_report import FIRST, write_report


def sample(task, seed, count=10, long=False, gain=True):
    rows = []
    for i in range(30):
        selected = i < count
        swapped = (29 - i) < count
        def arm(cut, win):
            return dict(step=180 if win else 200, success=win, cut=cut)
        arms = {"A": arm(None, not gain),
                "S": arm(80 + 5 * i if selected else None, gain if selected else not gain),
                "M": arm(80 if swapped else None, not gain)}
        if long:
            arms["L"] = arm(arms["S"]["cut"], not gain)
        rows.append(dict(task=task, seed=seed, init=i + 20, donor=49 - i, arms=arms))
    return dict(task=task, seed=seed, items=rows)


class StageReportTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)

    def save(self, data, label=None):
        folder = self.out / "batches" / (label or f"{data['task']}-{data['seed']}")
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "result.json").write_text(json.dumps(data))

    def test_paired_trigger_and_seeds(self):
        self.save(sample(2, FIRST[1]))
        self.save(sample(2, 5000042, gain=False))
        result = write_report(self.out)
        self.assertEqual(result, json.loads((self.out / "主动介入汇总.json").read_bytes()))
        self.assertEqual(len(result["缺失种子"]["2"]), 7)
        g = result["前八个种子"]["任务"]["2"]
        self.assertEqual(g["全量"]["S-A"]["净救回"], 10)
        self.assertEqual(g["全量"]["S-M"]["救回"], 10)
        self.assertAlmostEqual(g["全量"]["触发率%"]["S"], 100 / 3)
        self.assertEqual(g["全量"]["S切点中位数"], 102.5)
        self.assertEqual(g["触发子集"]["配对数"], 10)
        self.assertEqual(g["触发子集"]["触发"]["M"], 0)
        self.assertEqual(g["逐种子"][0]["触发子集"]["S-A"]["净百分点"], 100)
        self.assertEqual(result["追加种子"]["任务"]["2"]["全量"]["S-A"]["损失"], 10)
        self.assertNotIn("L-A", g["全量"])

    def test_macro_layout_repeat_and_optional_long(self):
        self.save(sample(1, FIRST[0], 0, True))
        self.save(sample(2, FIRST[0], 10, False))
        self.save(sample(5, FIRST[0], 10, True, False))
        first = write_report(self.out)["前八个种子"]
        self.save(sample(5, FIRST[1], 10, True, False))
        group = write_report(self.out)["前八个种子"]
        self.assertEqual(group["扩展宏平均"]["全量"]["任务"], [2, 5])
        self.assertEqual(group["扩展宏平均"]["全量"]["S-A"]["净百分点"], 0)
        self.assertEqual(group["扩展宏平均"]["全量"]["S-A"]["正向任务"], [2])
        self.assertNotIn("L-A", group["扩展宏平均"]["全量"])
        self.assertEqual(group["原生谓词宏平均"]["全量"]["任务"], [5])
        self.assertAlmostEqual(group["原生谓词宏平均"]["全量"]["L-S"]["净百分点"], 100 / 3)
        self.assertEqual(group["任务"]["5"]["全量"]["S-A"]["95%区间"],
                         first["任务"]["5"]["全量"]["S-A"]["95%区间"])
        self.assertEqual(group["任务"]["5"]["触发子集"]["L-S"]["救回"], 20)
        self.assertIsNone(group["任务"]["1"]["触发子集"]["S-A"]["净百分点"])
        self.assertIn("L-S", (self.out / "主动介入汇总.md").read_text())

    def test_invalid_and_duplicate(self):
        batch = sample(45, FIRST[0])
        self.save(batch)
        self.save(batch, "copy")
        batch["items"].pop()
        self.save(batch, "partial")
        (self.out / "batches" / "running").mkdir()
        result = write_report(self.out)
        self.assertEqual(result["前八个种子"]["任务"], {})
        self.assertEqual(len(result["批次"]), 4)
        self.assertEqual(result["追加种子"]["扩展宏平均"]["全量"]["任务"], [])

    def test_incomplete_long_and_single_layout(self):
        batch = sample(63, FIRST[1], 1, True)
        del batch["items"][0]["arms"]["L"]
        self.save(batch)
        group = write_report(self.out)["前八个种子"]["任务"]["63"]
        self.assertFalse(group["长令齐全"])
        self.assertNotIn("L-S", group["全量"])
        self.assertEqual(group["触发子集"]["S-A"]["95%区间"], None)


if __name__ == "__main__":
    unittest.main()
