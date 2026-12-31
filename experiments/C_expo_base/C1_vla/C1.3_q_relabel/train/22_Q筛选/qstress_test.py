"""只用本地合成回执做一致性、异常和拒绝晋级测试。"""

import tempfile
import unittest
from pathlib import Path

import qstress as s


def sample(deficit=0):
    order = [
        {"初态": i, "条件": c, "快照": f"{i}-{c}"} for i in s.IDS for c in s.CONDITIONS
    ]
    pack = {
        "注册散列": s.digest(s.protocol()),
        "快照散列": s.digest(order),
        "快照": order,
    }
    groups = {}
    for seed in (542, 642):
        groups[seed] = {}
        for arm in "BLR":
            rows = []
            n = 8 - deficit if arm == "L" else 8
            for a in order:
                i = a["初态"]
                k = n if a["条件"] == s.CONDITIONS[1] else 8
                suc = s.IDS.index(i) < k
                end = 148 if suc else 200
                key = [seed, i]
                rows.append(
                    {
                        **a,
                        "成功": suc,
                        "步": end,
                        "逐块随机键": [key] * ((end - 11) // 5),
                        "首键": key,
                    }
                )
            groups[seed][arm] = {
                "通过": True,
                "更新": 260,
                "训练种子": seed,
                "臂": arm,
                "归一化散列": s.NORM,
                "注册散列": pack["注册散列"],
                "快照散列": pack["快照散列"],
                "逐局": rows,
                "对照成功": 8,
                "扰动成功": n,
            }
    return pack, groups


class TestStress(unittest.TestCase):
    def test_complete(self):
        p, g = sample()
        self.assertTrue(s.compare(p, g, "L", "R")["通过"])
        p, g = sample(3)
        out = s.compare(p, g, "L", "R")
        self.assertFalse(out["通过"])
        self.assertTrue(out["严重退化"])
        self.assertEqual(out["逐种子"][542]["B"]["差中差"], -3)
        g[542] = sample(1)[1][542]
        self.assertFalse(s.compare(p, g, "L", "R")["严重退化"])

    def test_changed_snapshot_or_noise(self):
        for field in ("快照", "首键", "逐块随机键"):
            p, g = sample()
            g[542]["R"]["逐局"][0][field] = []
            with self.assertRaises(ValueError):
                s.compare(p, g, "L", "R")

    def test_missing(self):
        p, g = sample()
        g[642]["B"]["逐局"].pop()
        with self.assertRaises(ValueError):
            s.compare(p, g, "L", "R")
        self.assertFalse(s.gate({})["通过"])

    def test_no_overwrite(self):
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "test.json"
            s.create(f, s.protocol())
            s.create(f, s.protocol())
            with self.assertRaises(ValueError):
                s.create(f, {})
            self.assertEqual(s.digest(s.protocol()), s.sha(f))


if __name__ == "__main__":
    unittest.main()
