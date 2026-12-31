"""合成主评样本，只在内存检验统计与异常处理。"""

import copy
import hashlib
import json
import unittest

import numpy as np

import fpaired as f


def sample(arm, seed, winners=(), entered=(), traced=False):
    rows = []
    trials = []
    for i in f.IDS:
        win = i in winners
        n = 130 if win else 200
        t = (100 if arm == "D" else 110) if win or i in entered else None
        row = {
            "初态": i,
            "整任务成功": win,
            "步": n,
            "超时": not win,
            "入屉": t,
            "关屉": n if win else None,
            "入屉后至结束": n - t if t is not None else None,
        }
        if traced:
            actions = np.zeros((n, 7), dtype="<f4")
            keys = [[i, k] for k in range((n + 4) // 5)]
            row.update(
                动作=actions.tolist(),
                动作摘要=hashlib.sha256(actions.tobytes()).hexdigest(),
                首块=actions[:10].tolist(),
                初始物理与观测=f"{i:064x}",
                初始观测={k: f"{i:064x}" for k in ("image", "wrist_image", "state")},
                随机键=keys[0],
                下一键=keys[1],
                逐块随机键=keys,
            )
        rows.append(row)
        trials.append({"steps": n, "success": win, "init_id": i, "command": f.COMMAND})
    count = len(winners)
    misses = len(set(entered) - set(winners))
    task = {
        "episodes": 30,
        "successes": count,
        "success_rate": count / 30,
        "trials": trials,
    }
    metric = {
        "teacher_calls": 0,
        "split": "test",
        "sft_only": True,
        "tasks": {f.TASK: task},
        "macro_success_rate": count / 30,
    }
    out = {
        "组": f"100_{arm}_{seed}_130",
        "训练种子": seed,
        "更新": 130,
        "评估种子": 42,
        "评估秒": 15.0,
        "局数": 30,
        "逐局": rows,
        "评估": metric,
        "整任务成功": count,
        "超时": 30 - count,
        "曾入屉": count + misses,
        "曾关屉": count,
        "未入屉": 30 - count - misses,
        "入屉后未完成": misses,
    }
    if traced:
        out.update(臂=arm, 归一化散列=f.NORM, LoRA散列="a" * 64, 训练随机键="b" * 64)
    return out


class PairedTest(unittest.TestCase):
    def test_average_before_resampling(self):
        a = sample("D", 842, [20, 21], [22])
        b = sample("B", 842, [21, 22], [20])
        c = sample("D", 942, [21, 22])
        d = sample("B", 942, [20, 21])
        x = f.paired([a, c], [d, b])
        self.assertEqual(x["训练种子"], [842, 942])
        self.assertEqual([x[k] for k in ("独胜", "独负", "净胜")], [1, 1, 0])
        self.assertEqual(x["净胜95%区间"], [0, 0])
        self.assertEqual(x["共同入屉"], 2)
        self.assertEqual(x["可比较入屉布局数"], 3)
        self.assertEqual(x["首次入屉步差均值"], -10)
        self.assertEqual(x["逐种子"][1]["独胜布局"], [22])
        self.assertEqual(x["逐种子"][0]["对照"]["入屉后未完成"], 1)
        self.assertEqual(x, f.paired([c, a], [b, d]))
        json.dumps(x, allow_nan=False)

    def test_empty_and_ceiling(self):
        x = f.paired([sample("D", 742, f.IDS)], [sample("B", 742)])
        self.assertEqual(x["净胜95%区间"], [30, 30])
        self.assertEqual(x["成功率差95%区间"], [1, 1])
        self.assertIsNone(x["首次入屉步差均值"])
        self.assertIsNone(x["首次入屉步差中位数"])
        self.assertEqual(x["对照"]["超时"], 30)

    def test_deny_bad_runs(self):
        a = sample("D", 742)
        b = sample("B", 742)
        for left, right in (
            ([], []),
            ([a], [a]),
            ([a, a], [b, b]),
            ([a], [sample("B", 842)]),
            ([a], [dict(b, 更新=64)]),
            ([a], [dict(b, 局数=10)]),
            ([a], [dict(b, 整任务成功=1)]),
            ([a], [dict(b, 评估秒=float("nan"))]),
            ([a], [dict(b, 逐局=b["逐局"][:-1])]),
            ([a], [dict(b, 逐局=[b["逐局"][1], *b["逐局"][1:]])]),
            ([a], [dict(b, 评估=dict(b["评估"], teacher_calls=1))]),
        ):
            with self.assertRaises(ValueError):
                f.paired(left, right)

    def test_reconcile_trials(self):
        a = sample("D", 742, [20])
        b = sample("B", 742)
        for k, v in [
            ("入屉", None),
            ("关屉", None),
            ("超时", True),
            ("整任务成功", 1),
            ("入屉", 131),
            ("步", 0),
            ("步", 201),
        ]:
            bad = copy.deepcopy(a)
            bad["逐局"][0][k] = v
            with self.assertRaises(ValueError):
                f.paired([bad], [b])
        bad = copy.deepcopy(b)
        bad["评估"]["tasks"][f.TASK]["trials"][0]["success"] = True
        with self.assertRaises(ValueError):
            f.paired([a], [bad])

    def test_full_trace(self):
        a = sample("D", 742, [20], traced=True)
        b = sample("B", 742, traced=True)
        self.assertEqual(f.paired([a], [b])["净胜"], 1)
        for k, v in [
            ("初始物理与观测", "c" * 64),
            ("动作摘要", "d" * 64),
            ("首块", np.ones((10, 7)).tolist()),
            ("逐块随机键", [[20, 0], [20, 1], *[[20, k + 42] for k in range(38)]]),
        ]:
            bad = copy.deepcopy(b)
            bad["逐局"][0][k] = v
            with self.assertRaises(ValueError):
                f.paired([a], [bad])
        with self.assertRaises(ValueError):
            f.paired([a], [sample("B", 742)])


if __name__ == "__main__":
    unittest.main()
