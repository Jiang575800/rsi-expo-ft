"""纯 CPU 合成校验。不加载 CUDA、模拟器或项目数据。"""

import copy
import unittest
from unittest.mock import patch

import numpy as np

import fbranch as f


def trial():
    x = {
        "row": 5800,
        "episode": 1,
        "init": 3,
        "phase": 1,
        "start": 190,
        "weights": [0.75, 0.25, 0.0, 0.0],
        "top": 0,
    }
    z = {
        **x,
        "contract": "test",
        "rep": 1,
        "seed": f.SEED + 10**7 + x["row"],
        "arms": {},
    }
    hashes = []
    for i, k in enumerate("B1234"):
        success = k in "B23"
        end = {"B": 198, "2": 195, "3": 197}.get(k, 200)
        events = [
            [n, success and n >= 195, success and n == end, False, 0.1, -0.1]
            for n in range(end + 1)
        ]
        chunk = np.full((5, 7), i / 8, dtype=np.float32)
        h = f.digest(chunk)
        hashes.append(h)
        blocks = [
            {
                "step": n,
                "executed": min(5, end - n),
                "actions": chunk.tolist(),
                "sha": h,
                "after": "same",
            }
            for n in range(190, end, 5)
        ]
        z["arms"][k] = {
            "initial": "first",
            "start": {"step": 190},
            "prefix_sha": "prefix",
            "keys": [[1, 2]] if end > 195 else [],
            "blocks": blocks,
            "end": end,
            "success": success,
            "discounted_return": float(success) * 0.99 ** (end - 191),
            "inside": success,
            "closed": success,
            "events": events,
            "first_in": 195 if success else None,
            "first_closed": end if success else None,
            **f.grasp_summary(events, 190),
        }
    return x, z, hashes


class BranchTest(unittest.TestCase):
    def test_gates(self):
        idx, w = f.probabilities([-1, 0, 1, 2, 3], 1)
        self.assertEqual(idx, 3)
        np.testing.assert_allclose(w, [0, 0, 1 / (1 + np.e), np.e / (1 + np.e)])
        with self.assertRaises(ValueError):
            f.probabilities([0, 0, 0, 0, 0], 1)

    def test_common_noise_and_block(self):
        x, z, h = trial()
        f.validate(z, x, "test", h, 1)
        for k, v in [
            ("keys", [[3, 4]]),
            ("prefix_sha", "bad"),
            ("end", 199),
            ("discounted_return", 1.0),
        ]:
            c = copy.deepcopy(z)
            c["arms"]["1"][k] = v
            with self.assertRaises(ValueError):
                f.validate(c, x, "test", h, 1)
        with self.assertRaises(ValueError):
            f.validate(z, x, "test", h[::-1], 1)
        with self.assertRaises(ValueError):
            f.validate(z, x, "test", h, 2)
        with self.assertRaises(ValueError):
            f.compare_noise({1: z}, {1: z})

    def test_grasp(self):
        ev = [
            [i, False, False, c]
            for i, c in enumerate([True, True, False, False, True, True])
        ]
        self.assertEqual(
            f.grasp_summary(ev, 2),
            {"lost": True, "regrasped": True, "loss_steps": [3], "regrasp_steps": [5]},
        )
        ev[3][1] = True
        self.assertFalse(f.grasp_summary(ev, 2)["lost"])

    def test_stats(self):
        x, z, _ = trial()
        xs = [dict(x, row=i, phase=i // 6, init=i % 3) for i in range(24)]
        data = {i: z for i in range(24)}
        with patch.object(f, "BOOT", 100):
            a = f.summarize(xs, [data])
            b = f.summarize(xs, [data, data])
        self.assertEqual(a["all"], b["all"])
        self.assertEqual(b["all"]["layouts"], 3)
        r = b["all"]["arms"]
        self.assertEqual([r[k]["success"] for k in f.ARMS], [24, 0, 12, 6])
        self.assertEqual(b["all"]["delta"]["D-U"]["net"], -6)
        self.assertEqual(r["D"]["delta_end_B_when_both"], -3.0)
        self.assertIsNone(r["T"]["delta_end_B_when_both"])
        self.assertFalse(f.harm_stages([a]))
        self.assertEqual(len(f.harm_stages([a, a])), 8)
        self.assertTrue(f.stable(b))


if __name__ == "__main__":
    unittest.main()
