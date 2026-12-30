"""合成布局和逐局回执，验证重载复核分层、退化判据、缺失/错配拒收。"""

import unittest

import qstress as s
import qstress_final as f


def fake():
    pack = {
        "候选": [
            {
                "初态": i,
                "层": "官方" if i in s.FRESH else "未剪枝",
                "复位": [str(i)] * 2,
                "有效": True,
            }
            for i in s.FRESH + s.EXTRA
        ],
        "快照": [
            {"初态": i, "条件": t, "快照": str(i) + t}
            for i in s.IDS
            for t in s.CONDITIONS
        ],
    }
    reports = {}
    for seed in f.TARGETS:
        for a in f.ARMS:
            rows = []
            for t, ids in zip(
                f.SECTIONS, (s.FRESH, s.EXTRA, s.IDS, s.IDS), strict=True
            ):
                for k, i in enumerate(ids):
                    stress = t in s.CONDITIONS
                    threshold = 3 if t == s.CONDITIONS[1] and a == "L" else 7
                    suc = k < threshold
                    step = 147 if suc else 200
                    start = 15 if stress else 0
                    key = [seed if stress else 42, i]
                    rows.append(
                        {
                            "初态": i,
                            "层": t,
                            "快照": str(i) + t if stress else str(i),
                            "步": step,
                            "成功": suc,
                            "入屉": 110 if suc else None,
                            "超时": not suc,
                            "首键": key,
                            "逐块随机键": [key] * ((step - start + 4) // 5),
                        }
                    )
            rows.sort(
                key=lambda r: (
                    r["层"] in s.CONDITIONS,
                    r["初态"],
                    r["层"] == s.CONDITIONS[1],
                )
            )
            reports[f"{seed}_{a}"] = {
                "逐局": rows,
                "成功分层": f.counts(rows),
                "重载校准": {},
                "总秒": 10,
            }
    return pack, reports


class TestFinal(unittest.TestCase):
    def test_summary(self):
        pack, reports = fake()
        result = f.analyze(reports, pack)
        self.assertTrue(result["严重退化提示"])
        self.assertTrue(result["因重载复现不稳禁止晋级"])
        self.assertEqual(result["逐种子"][142]["L减对照"]["R"]["差中差"], -4)
        self.assertEqual(result["按布局聚类比例差"]["R"]["官方"]["布局"], 6)
        self.assertEqual(result["按布局聚类比例差"]["R"]["未剪枝"]["布局"], 24)
        self.assertEqual(result["按布局聚类比例差"]["R"]["横向扰动"]["布局"], 12)

    def test_missing(self):
        pack, reports = fake()
        reports["142_R"]["逐局"].pop()
        with self.assertRaises(ValueError):
            f.analyze(reports, pack)

    def test_noise(self):
        pack, reports = fake()
        reports["242_L"]["逐局"][0]["逐块随机键"][7] = [1, 2]
        with self.assertRaises(ValueError):
            f.analyze(reports, pack)

    def test_snapshot(self):
        pack, reports = fake()
        reports["242_L"]["逐局"][17]["快照"] = "漂移"
        with self.assertRaises(ValueError):
            f.analyze(reports, pack)


if __name__ == "__main__":
    unittest.main()
