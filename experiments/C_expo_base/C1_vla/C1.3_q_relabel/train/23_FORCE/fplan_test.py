"""合成测试只验证判据，任何测试数值均不写实验回执。"""

import unittest

import fplan as f


class TestDecisions(unittest.TestCase):
    def setUp(self):
        self.s = {"B": 15, "BP": 16, "M": 17, "D": 17, "T": 19, "U": 15}
        self.reps = {
            k: {"B": 15, "M": 17, "D": 18, "E10": 16, "U": 15} for k in (842, 942)
        }
        self.stress = {k: {a: (6, 5) for a in self.reps[k]} for k in self.reps}

    def first(self, flips=1, stable=True, harm=False, wide=False):
        return f.screen(self.s, flips, stable=stable, recovery_harm=harm, expanded=wide)

    def test_priority(self):
        self.assertEqual(self.first()["候选方法"], "D")
        self.s["M"] = 18
        self.assertEqual(self.first()["候选方法"], "T")
        self.s["BP"] = 17
        self.s["T"] = 17
        self.assertIsNone(self.first(2)["候选方法"])

    def test_noisy(self):
        self.assertIsNone(self.first(5)["候选方法"])
        self.assertIsNone(self.first(stable=False)["候选方法"])
        self.assertIsNone(self.first(harm=True)["候选方法"])
        self.s["BP"] = 18
        self.assertIsNone(self.first(3)["候选方法"])

    def test_reject(self):
        with self.assertRaises(ValueError):
            self.first(0)
        self.s.pop("D")
        with self.assertRaises(ValueError):
            self.first()

    def test_negative(self):
        self.s.update(D=12, T=11)
        self.assertIn("停止", self.first()["结论与下一步"])
        self.s.update(T=16)
        self.assertIn("扩覆盖", self.first()["结论与下一步"])
        self.assertIn("停止", self.first(wide=True)["结论与下一步"])

    def test_replicate(self):
        z = f.replicate("D", self.reps, self.stress)
        self.assertEqual(z["候选方法"], "D")
        self.assertFalse(z["可直接提交"])
        self.reps[942]["U"] = 16
        self.assertIsNone(f.replicate("D", self.reps, self.stress)["候选方法"])

    def test_recovery(self):
        for v in self.stress.values():
            v["D"] = (10, 4)
        self.assertTrue(f.replicate("D", self.reps, self.stress)["受扰预警"])
        self.stress[942] = {a: (5, 0) for a in self.reps[942]}
        self.assertTrue(f.replicate("D", self.reps, self.stress)["受扰地板"])

    def test_control(self):
        for v in self.reps.values():
            v["E10"] = 19
        self.assertTrue(f.replicate("D", self.reps, self.stress)["两种子均输E10"])
        self.assertTrue(
            f.replicate(
                "D",
                self.reps,
                self.stress,
                {s: dict(r, B=20) for s, r in self.reps.items()},
            )["520反转"]
        )

    def test_teacher(self):
        self.assertIn(
            "保留",
            f.refresh(
                {842: (19, 17, 18)}, prefix_verified=True, intersection_adequate=True
            )["结论与下一步"],
        )
        self.assertIn(
            "暂停",
            f.refresh(
                {842: (20, 17, 18)}, prefix_verified=False, intersection_adequate=True
            )["结论与下一步"],
        )

    def test_closed(self):
        y = {"B": 10, "W": 21, "U": 10}
        z = f.online(
            80, y, y, prereq=False, comparable=True, hits={"U": 2, "W": 3}, stable=True
        )
        self.assertFalse(z["可直接提交"])
        self.assertIn("停止", z["结论与下一步"])


if __name__ == "__main__":
    unittest.main()
