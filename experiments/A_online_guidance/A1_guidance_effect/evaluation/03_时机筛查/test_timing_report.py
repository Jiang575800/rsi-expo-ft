"""用可手算的成对结果核对时机实验，不运行仿真或教师。"""

import json
import tempfile
import unittest
from pathlib import Path

import timing_report as tr


def arm(cut=None, success=False, lift=None):
    return dict(cut=cut, success=success, step=230 if success else 250, lift50=lift, lift75=lift)


def batch(mode, seed, origin=None):
    items = []
    for i in range(20, 50):
        sol = 85 if i == 20 and mode != "fresh" else None
        at = (sol or 100) if mode == "anchor" else None
        layer = "slow" if i < 30 else "moving" if i < 40 else "unclosed"
        arms = dict.fromkeys(tr.ARMS[mode], arm())
        if mode == "anchor":
            arms.update(A=arm(None, False, False),
                        NOW=arm(at, origin == 142, True),
                        WAIT15=arm(at + 15, False, False),
                        WAIT30=arm(at + 30, False, None))
            arms["SOL"] = arms["A" if sol is None else "NOW"]
        else:
            arms.update(A=arm(None, layer == "moving"),
                        F100=arm(100, layer != "moving"),
                        D0=arm(75), D15=arm(90, True), D30=arm(105),
                        P15=arm(90, True) if i < 30 else arm(None, layer == "moving"),
                        P30=arm(105))
            arms["G100"] = arms["F100" if layer == "slow" else "A"]
            arms["C100"] = arms["F100" if layer != "unclosed" else "A"]
            arms["W115"] = arm(115, i < 25) if layer == "slow" else arms["A"]
            arms["W130"] = arm(130, i < 28) if layer == "slow" else arms["A"]
            arms["R115"] = arms["W115" if i < 23 else "A"]
            arms["R130"] = arms["W130" if i < 26 else "A"]
            if mode == "original":
                arms.update(SOL=arm(sol, True) if sol else arms["A"],
                            SAFE=arm(sol, True) if sol else arms["A"],
                            SOL15=arm(100, True) if sol else arms["A"])
        items.append(dict(init=i, seed=seed, origin_seed=origin or seed, stratum=layer,
                          sol_cut=sol, anchor=at, t0=75, arms=arms))
    return dict(mode=mode, seed=seed, items=items)


class TimingReportTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)

    def save(self, name, content):
        p = self.out / "batches" / name / "result.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(content))
        return p

    def test_fresh_and_original(self):
        self.save("a", batch("fresh", tr.FIRST[3]))
        self.save("b", batch("fresh", 12345))
        self.save("c", batch("original", 142))
        report = tr.write_report(self.out)
        self.assertEqual(len(report["前八批缺失"]), 7)
        first = report["新种子前八批"]
        self.assertEqual(first["配对数"], 30)
        self.assertEqual(report["新种子全部"]["配对数"], 60)
        self.assertIn("SOL15", report["原种子复算"]["相对主令"])
        contrast = first["相对主令"]["G100"]
        self.assertEqual((contrast["救回"], contrast["损失"]), (10, 0))
        self.assertEqual(contrast["区间"], report["新种子全部"]["相对主令"]["G100"]["区间"])
        expected = first["等量随机对照"]
        self.assertEqual(expected["等量随机期望成功"], 10)
        self.assertEqual(expected["相对期望净增"], 10)
        self.assertEqual(first["强制介入分层"]["moving"]["损失"], 10)
        self.assertEqual(first["强制介入分层"]["slow"]["救回"], 10)
        self.assertEqual(first["时机和筛选"][0]["净救回"], 30)
        self.assertEqual(first["时机和筛选"][2]["净救回"], -10)
        self.assertEqual(first["强制介入分层"]["ended"]["区间"], None)
        text = (self.out / "时机实验汇总.md").read_text()
        self.assertIn("G100 对 A", text)
        self.assertIn("WAIT15", text)

    def test_wait_and_review_keep_same_slow_population(self):
        self.save("fresh", batch("fresh", tr.FIRST[0]))
        self.save("original", batch("original", 142))
        report = tr.write_report(self.out)
        for group in ("新种子全部", "原种子复算"):
            result = report[group]
            self.assertEqual([d["净救回"] for d in result["等待和复查"]], [-5, -2, -2, -2, -7, -4])
            self.assertEqual({d["配对数"] for d in result["等待和复查"]}, {30})
            slow = result["迟滞子集相对主令"]
            self.assertEqual({d["配对数"] for d in slow.values()}, {10})
            self.assertEqual(slow["R115"]["实际介入"], 3)
            self.assertEqual(slow["R130"]["实际介入"], 6)
            self.assertEqual(slow["W115"]["实际介入"], 10)
            self.assertEqual(slow["G100"]["净百分点"], 100)
            self.assertEqual(slow["R115"]["净百分点"], 30)

    def test_anchor_weighting_and_common_windows(self):
        for i, origin in enumerate([142, 142, 242]):
            self.save(str(i), batch("anchor", 601 + i, origin))
        result = tr.write_report(self.out)
        selected = result["锚点"]["分层"]["原先介入"]
        now = selected["相对主令"]["NOW"]
        self.assertEqual((now["配对数"], now["现场数"], now["布局数"]), (3, 2, 1))
        self.assertIsNone(now["区间"])
        self.assertAlmostEqual(now["净百分点"], 50.0)
        self.assertEqual(selected["相对立即"][0]["损失"], 2)
        self.assertEqual(selected["共同窗口抬升"]["50"][0]["救回"], 3)
        self.assertEqual(selected["共同窗口抬升"]["75"][2]["缺失"], 3)
        self.assertEqual(result["锚点"]["分层"]["原先保持"]["相对主令"]["SOL"]["净救回"], 0)

    def test_duplicate_and_partial_excluded(self):
        self.save("a", batch("fresh", tr.FIRST[1]))
        self.save("b", batch("fresh", tr.FIRST[1]))
        partial = batch("original", 242)
        partial["items"].pop()
        self.save("partial", partial)
        self.save("invalid", {}).write_text("{")
        (self.out / "batches" / "waiting").mkdir()
        first = tr.write_report(self.out)
        self.assertIsNone(first["新种子前八批"])
        self.assertIsNone(first["原种子复算"])
        self.assertEqual(len(first["批次"]), 5)
        self.assertEqual(first, json.loads((self.out / "时机实验汇总.json").read_text()))

    def test_exact_random_per_batch(self):
        one = batch("fresh", tr.FIRST[0])
        two = batch("fresh", tr.FIRST[1])
        for x in one["items"]:
            x["stratum"] = "unclosed"
            x["arms"]["G100"] = x["arms"]["C100"] = x["arms"]["A"]
            for name in tr.SLOW:
                x["arms"][name] = x["arms"]["A"]
        for x in two["items"]:
            x["arms"]["A"] = arm()
            if x["stratum"] != "slow":
                for name in tr.SLOW:
                    x["arms"][name] = x["arms"]["A"]
            if x["stratum"] == "unclosed":
                x["arms"]["C100"] = x["arms"]["A"]
        self.save("one", one)
        self.save("two", two)
        data = tr.write_report(self.out)["新种子前八批"]["等量随机对照"]
        self.assertEqual([v["等量随机期望成功"] for v in data["分批"]], [10.0, 5.0])
        self.assertEqual(data["相对期望净增"], 5.0)


if __name__ == "__main__":
    unittest.main()
