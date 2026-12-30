"""运行 python3 -B -m unittest test_pair_audit。所有篡改用例只修改内存副本。"""

import unittest

import pair_audit as audit


class PairChecks(unittest.TestCase):
    def test_confirmation_requires_three_consecutive_steps(self):
        trace = [
            {"step": i, "contact": True, "double_contact": i != 49, "bowl_height": 1.02}
            for i in range(48, 53)
        ]
        times = audit.milestones(trace, 1.0)
        self.assertEqual(times, {"接触": 48, "持续双指": 52, "持续抬升": 50, "同时抬升夹持": 52})
        row = {"切点": 0, **times}
        self.assertTrue(audit.occurred(row, "持续抬升", 50))
        self.assertFalse(audit.occurred(row, "同时抬升夹持", 50))
        self.assertIsNone(audit.milestones(trace[:4], 1.0)["同时抬升夹持"])

    def test_tampering_detected(self):
        lock = audit.load(audit.BASE / "锁定快照.json")
        receipt = audit.load(audit.BASE / "运行核验.json")
        for field, change in [
            ("快照摘要", lambda d: d["snapshot"]["actions"][0].__setitem__(0, 0)),
            ("配对随机键", lambda d: d["B"]["keys"][10].__setitem__(0, -1)),
            ("指令不符", lambda d: d["B"]["trajectory"][50].update(prompt=receipt["subgoal"])),
            ("动作越界", lambda d: d["B"]["trajectory"][0]["action"].__setitem__(0, 2)),
            ("步号不连续", lambda d: d["A"]["trajectory"][0].update(step=0)),
            ("原生成功", lambda d: d["B"]["trajectory"][-1].update(placed=False)),
            ("超时步", lambda d: d["A"].update(step=249, trajectory=d["A"]["trajectory"][:-1])),
        ]:
            with self.subTest(field=field):
                data = audit.load(audit.BASE / "分支结果/36-42-100.json")
                change(data)
                with self.assertRaisesRegex(ValueError, field):
                    audit.pair_row(data, lock, receipt, {"init_id": 36, "steps": 250, "success": False})

    def test_archive(self):
        result, rows = audit.audit()
        self.assertEqual(len(rows), 14)
        self.assertEqual(result["核验"]["重叠随机键"], 305)
        self.assertEqual(result["核验"]["分支控制步"], 3358)
        for label, counts in (("50步", (3, 6)), ("75步", (8, 8)), ("终局", (13, 10))):
            events = result["分支后累计事件"][label]
            self.assertEqual(events["持续抬升"], events["同时抬升夹持"])
            self.assertEqual(tuple(events["持续抬升"][c] for c in "AB"), counts)
        self.assertEqual(result["原生终局"]["仅B"], [29, 36, 41])
        self.assertEqual(result["原生终局"]["仅A"], [21, 26, 32, 43, 48])
        self.assertEqual(result["原生终局"]["配对95%区间"], [-0.5, 4 / 14])
        self.assertEqual(result["仅明确批注停滞了（敏感性）"]["对数"], 10)
        self.assertEqual(result["12月12日历史A对照"]["成败翻转"], [29, 49])
        self.assertEqual(sum(arm["仍有手指接触"] for arm in result["成功点接触"].values()), 17)
        times = result["开局后累计成功（事后描述）"]
        self.assertEqual([(v["A"], v["B"]) for v in times.values()], [(3, 6), (7, 6), (11, 9)])


if __name__ == "__main__":
    unittest.main()
