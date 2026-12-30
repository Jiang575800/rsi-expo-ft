"""本地 CPU 自检。只用真实固定池起点和模拟优势，不读取模型或写入实验产物。"""

import hashlib
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import qmask as q


class FixedPoolTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = q.ROOT / "plan.json"
        if not path.exists():
            path = q.ROOT.parent / "任务5固定池-20261216" / "plan.json"
        assert q.sha(path) == q.PLAN_SHA
        cls.plan = json.loads(path.read_bytes())
        cls.split = cls.plan["split"]
        rng = np.random.default_rng(709)
        cls.items = []
        for j, (lo, hi) in zip(
            cls.split["train_online"], cls.split["ranges"]["train_online"], strict=True
        ):
            edges = cls.split["online_edges"][str(j)]
            for t in range(0, hi - lo - 4, 5):
                cls.items.append(
                    {
                        "row": lo + t,
                        "episode": j,
                        "start": t,
                        "phase": int(np.searchsorted(edges, t, side="right")),
                        "length": 5,
                        "valid": True,
                        "adv": float(rng.normal()),
                    }
                )
        cls.buf = json.dumps(cls.items).encode()
        cls.masks = q.build_masks(
            cls.plan, cls.items, hashlib.sha256(cls.buf).hexdigest()
        )
        cls.blob = json.dumps(cls.masks).encode()

    def run_arm(self, arm, seed=42, steps=130):
        real_read = Path.read_bytes

        def read(path):
            if path.name == "qscore.json":
                return self.buf
            if path.name == "qmasks.json":
                return self.blob
            return real_read(path)

        draws = q.fixed_draws(self.plan, seed, steps)
        with patch.object(Path, "read_bytes", read):
            weights, report = q.weights_for_run(self.plan, draws, arm, seed)
        return draws, weights, report

    def test_alignment(self):
        draws = q.fixed_draws(self.plan, 42, 130)
        pos = q.supervision_map(draws, self.split)
        # 从单局行范围独立计算每个三维位置，重点覆盖相邻在线成功局和填充。
        ends = {
            r: hi
            for lo, hi in self.split["ranges"]["train_online"]
            for r in range(lo, hi)
        }
        for step, batch in enumerate(draws):
            for i, row in enumerate(batch):
                expected = [
                    row + t if row in ends and row + t < ends[row] else -1
                    for t in range(10)
                ]
                self.assertEqual(pos[step, i].tolist(), expected)
        s = self.masks["summary"]
        self.assertEqual(
            (s["完整五步块数"], s["正曝光可评分块数"], s["填充位置"], s["可评分曝光"]),
            (435, 434, 562, 20698),
        )
        self.assertEqual(s["配平层数"], 36)
        self.assertGreater(
            s["分组"]["H"]["曝光加权分位"], s["分组"]["L"]["曝光加权分位"]
        )

    def test_endpoints(self):
        for seed, steps in ((42, 130), (142, 520), (242, 260)):
            d, w, _ = self.run_arm("B", seed, steps)
            self.assertTrue(np.all(w == 1))
            for arm in (*q.HARD, "P", "S", "E10"):
                with self.subTest(arm=arm, seed=seed):
                    draws, weights, report = self.run_arm(arm, seed, steps)
                    np.testing.assert_array_equal(d, draws)
                    self.assertFalse(report["回退更新"])
                    self.assertTrue(np.any(weights != 1))
                    if arm in q.HARD:
                        self.assertTrue(report["逐局逐阶段配平"])
                        self.assertEqual(
                            report["每轮屏蔽曝光数"],
                            self.masks["summary"]["每轮屏蔽曝光数"],
                        )
                        starts = self.masks["seeds"][str(seed)][arm]
                        rows = [r + i for r in starts for i in range(5)]
                        actual = q.supervision_map(draws, self.split)
                        np.testing.assert_array_equal(
                            weights == 0, np.isin(actual, rows)
                        )
                    elif arm == "E10":
                        self.assertTrue(np.all(weights[draws >= q.DEMOS] == 0))
                    else:
                        self.assertTrue(np.all(weights > 0))
            self.assertEqual(
                self.run_arm("R", seed, steps)[2]["训练权重散列"],
                self.run_arm("R", seed, steps)[2]["训练权重散列"],
            )
        self.assertNotEqual(
            self.masks["seeds"]["42"]["R"], self.masks["seeds"]["142"]["R"]
        )
        self.assertNotEqual(
            self.masks["seeds"]["42"]["R"], self.masks["seeds"]["42"]["R2"]
        )
        d, w, _ = self.run_arm("L", 142, 520)
        d0, w0, _ = self.run_arm("L", 142, 64)
        np.testing.assert_array_equal(d[:64], d0)
        np.testing.assert_array_equal(w[:64], w0)

    def test_reject(self):
        for bad in (
            [*self.items, self.items[0]],
            [dict(self.items[0], phase=3)],
            [dict(self.items[0], length=4)],
            [dict(self.items[0], adv=float("nan"))],
            [dict(self.items[0], row=self.split["val_ranges"][0][0])],
        ):
            with self.assertRaises(ValueError):
                q.build_masks(self.plan, bad, "")
        d = q.fixed_draws(self.plan, 42, 130)
        d[0, 0] = self.split["val_ranges"][0][0]
        with self.assertRaises(ValueError):
            q.supervision_map(d, self.split)
        tied = q.build_masks(
            self.plan, [dict(item, adv=1.0) for item in self.items], ""
        )
        self.assertEqual(tied["summary"]["配平层数"], 0)

    def test_fallback(self):
        raw = np.array([[[0.0, 0.0, 1.0]], [[0.0, 1.0, 1.0]], [[1.0, 1.0, 1.0]]])
        eligible = np.array(
            [[[True, True, False]], [[True, True, False]], [[False, False, False]]]
        )
        weights, scale, fallback = q.normalize(raw, eligible)
        self.assertEqual(fallback.tolist(), [True, False, False])
        self.assertEqual(scale.tolist(), [1.0, 2.0, 1.0])
        self.assertEqual(
            weights.tolist(), [[[1.0, 1.0, 1.0]], [[0.0, 2.0, 1.0]], [[1.0, 1.0, 1.0]]]
        )


if __name__ == "__main__":
    unittest.main()
