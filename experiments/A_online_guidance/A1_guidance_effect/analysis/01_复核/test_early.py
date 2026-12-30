"""以本地训练快照为夹具。运行 python3 -B test_early.py。"""

import unittest
from copy import deepcopy

from early import load_run, pair, summarize


class EarlyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.main, cls.guide = [load_run(51, mode)[1] for mode in ("main", "guide")]

    def test_results(self):
        a, b = map(summarize, (self.main, self.guide))
        self.assertEqual(a["成功累计步"], [215, 1969])
        self.assertEqual(b["成功累计步"], [215, 654, 872, 2191])
        self.assertEqual((a["半程成功数"], b["半程成功数"]), (1, 3))
        self.assertEqual((b["完整局"], b["截尾局"], b["截尾步数"]), (10, 1, 9))
        self.assertEqual((a["干预步"], b["干预步"]), (0, 200))
        grouped, rows = pair(51, self.main, self.guide)
        self.assertEqual(grouped["仅引导成功"], [11, 16, 5])
        self.assertEqual(grouped["截尾"], [13])
        self.assertEqual(len(rows), 11)

    def test_no_success(self):
        result = summarize([self.main[1]], budget=220)
        self.assertIsNone(result["首条成功步"])
        self.assertIsNone(result["第二条成功步"])
        self.assertEqual(result["每千控制步成功数"], 0)

    def test_misaligned(self):
        bad = deepcopy(self.guide)
        bad[2]["initial_obs_sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            pair(51, self.main, bad)
        with self.assertRaises(ValueError):
            pair(51, self.main, self.guide[:-1])

    def test_bad_budget_or_chunks(self):
        with self.assertRaises(ValueError):
            summarize(self.main[:-1])
        bad = deepcopy(self.main)
        bad[0]["chunks"][0]["executed"] -= 1
        with self.assertRaises(ValueError):
            summarize(bad)


if __name__ == "__main__":
    unittest.main()
