"""只使用历史对照和内存构造的虚拟 G 记录，禁止写入正式结果。"""
import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import score


def fixture(arm):
    out = []
    for i, c in sorted(score.load_controls().items()):
        t = c.get(arm.lower() + "_cut")
        step = c[arm.lower() + "_end"]
        out.append({"init": i, "seed": score.SEED, "cut": t, "success": bool(c[arm]),
                    "step": step, "source": "仅测试" + arm, "calls": (t or step - 1) // 5,
                    "errors": 0, "closed_at_cut": True if t else None,
                    "stable_at_cut": True if t else None, "extra": "允许其他字段"})
    return out


class ScoreTest(unittest.TestCase):
    def setUp(self):
        self.controls = score.load_controls()

    def test_reproduce_a(self):
        d, rows = score.score(fixture("A")[::-1], self.controls)
        self.assertEqual([x["布局"] for x in rows], list(range(20, 50)))
        self.assertEqual(d["成功局数"], {"A": 14, "S": 18, "G": 14})
        self.assertEqual(d["逻辑询问"], 1320)
        self.assertEqual(d["切令时机"]["漏切"]["局数"], 22)
        self.assertEqual(d["切令时机"]["双方未切"]["局数"], 8)
        self.assertEqual(d["配对"]["G−A"]["95%区间百分点"], [0, 0])
        self.assertEqual(d["配对"]["G−S"]["净增"], -4)
        self.assertEqual(len(d["避免S损失"]), 3)

    def test_reproduce_s(self):
        d, rows = score.score(fixture("S"), self.controls)
        self.assertEqual(d["逻辑询问"], 722)
        self.assertEqual(d["切令时机"]["同步"]["局数"], 22)
        self.assertEqual(d["配对"]["G−S"]["95%区间百分点"], [0, 0])
        self.assertEqual(d["配对"]["G−A"], d["配对"]["S−A"])
        self.assertEqual(d["配对"]["G−A"]["救回"], 7)
        self.assertEqual(d["配对"]["G−A"]["损失"], 3)
        self.assertEqual(d["配对"]["G−A"]["净差百分点"], 13.33)
        self.assertEqual(len(d["保住S救回"]), 7)
        self.assertIn("18/30", score.markdown(d))

    def test_early_late_and_reopened(self):
        episodes = fixture("S")
        for layout, t, closed in [(20, 70, True), (22, 75, False),
                                  (21, 95, False), (23, 85, False)]:
            episodes[layout - 20].update(cut=t, closed_at_cut=closed, stable_at_cut=False,
                                         calls=t//5, errors=1, step=250, success=False)
        d, _ = score.score(episodes, self.controls)
        self.assertEqual(d["早切细分"]["已关但未满5步"]["布局"], [20])
        self.assertEqual(d["早切细分"]["切时仍开"]["布局"], [22])
        self.assertEqual(d["切令时机"]["S未触发却切令"]["布局"], [21])
        self.assertEqual(d["切令时机"]["晚切"]["布局"], [23])
        self.assertEqual(d["未关稳就切令"]["局数"], 4)
        self.assertEqual(d["新增损失"], [22, 23])
        self.assertEqual(d["失败询问"], 4)
        self.assertEqual(d["有失败询问的布局"], [20, 21, 22, 23])

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            score.score(fixture("S")[:-1], self.controls)
        for edits in [{"init": 21}, {"seed": 1}, {"success": 1}, {"calls": 14},
                      {"cut": 71}, {"cut": 250}, {"cut": 70, "calls": 14},
                      {"errors": 15}, {"stable_at_cut": False}, {"closed_at_cut": False},
                      {"source": ""}, {"success": True}, {"step": 245}]:
            with self.subTest(edits=edits), self.assertRaises(ValueError):
                episodes = fixture("S")
                episodes[0].update(edits)
                score.score(episodes, self.controls)
        for edits in [{"step": 249}, {"success": False, "step": 250},
                      {"stable_at_cut": False}]:
            with self.subTest(edits=edits), self.assertRaises(ValueError):
                episodes = fixture("A")
                episodes[0].update(edits)
                score.score(episodes, self.controls)

    def test_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            raw, out = base/"summary.json", base/"report"
            raw.write_text(json.dumps(fixture("S")), encoding="utf-8")
            cmd = [sys.executable, "-B", score.__file__, str(raw), "--out", str(out),
                   "--controls", str(score.CONTROLS)]
            for _ in range(2):
                subprocess.run(cmd, capture_output=True, check=True)
            self.assertIn("**18/30**", (out/"结果.md").read_text(encoding="utf-8"))
            stats = json.loads((out/"统计.json").read_bytes())
            self.assertEqual(stats["逻辑询问"], 722)
            with (out/"逐局.csv").open(encoding="utf-8-sig") as f:
                self.assertEqual(len(list(csv.DictReader(f))), 30)
            raw.write_text(json.dumps(fixture("A")), encoding="utf-8")
            self.assertNotEqual(subprocess.run(cmd, capture_output=True).returncode, 0)
            self.assertEqual(json.loads((out/"统计.json").read_bytes()), stats)


if __name__ == "__main__":
    unittest.main()
