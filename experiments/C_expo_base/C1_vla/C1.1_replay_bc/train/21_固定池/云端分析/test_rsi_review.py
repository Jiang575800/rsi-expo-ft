"""仅用内存快照覆盖有效配对、完整性、截止、断联和不可信输入。"""

import io
import json
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import rsi_review as r

NOW = r.END - 3600


def run(arm, success=(10, 10, 10), seed=42, retry=""):
    stop = r.STEPS[len(success) - 1]
    checks = [
        {"step": n, "success": count, "inside": 30}
        for n, count in zip((32, 64, *r.STEPS), (12, 13, *success))
    ]
    return {
        "name": f"{arm}_{seed}_{stop}{retry}",
        "checks": checks,
        "updates": stop,
        "done": True,
        "checked": True,
    }


def report(*runs):
    return {
        "state": {"stage": "完成单组"},
        "runs": list(runs),
        "utc": NOW,
        "alive": True,
        "expired": False,
        "watchdog": {"action": "running", "timestamp": NOW},
        "notices": [],
    }


class ReviewTests(unittest.TestCase):
    def test_same_seed_and_common_steps_only(self):
        z = report(run("E8", (13, 15, 9)), run("E9", (10, 12)), run("E2", seed=142))
        self.assertFalse(r.review(z, NOW)["各训练种子"][42]["对照"])
        z["runs"].append(run("E2"))
        info = r.review(z, NOW)["各训练种子"][42]["对照"]["效率"]
        self.assertEqual(info["共同步数"], [130, 260])
        self.assertEqual(info["减各对照成功局数"], {"E2": [3, 5], "E9": [3, 3]})
        self.assertTrue(info["达复核线"])

    def test_failed_endpoint(self):
        z = report(run("E8", (13, 14, 9)), run("E9"), run("E2"))
        self.assertFalse(r.review(z, NOW)["各训练种子"][42]["对照"]["效率"]["达复核线"])

    def test_expert_control_not_part_of_threshold(self):
        z = report(run("E10", (15, 14, 12)), run("E1", (21, 23, 19)), run("E2"))
        info = r.review(z, NOW)["各训练种子"][42]["对照"]["专家"]
        self.assertTrue(info["达复核线"])
        self.assertEqual(info["减各对照成功局数"]["E1"], [-6, -9, -7])

    def test_cross_seed_recomputes_at_common_end(self):
        z = report(
            run("E6", (15, 16, 7)),
            run("E7"),
            run("E2"),
            run("E6", (17, 16), 142),
            run("E7", (10, 11), 142),
            run("E2", seed=142),
        )
        d = r.review(z, NOW)
        self.assertFalse(d["各训练种子"][42]["对照"]["分歧"]["达复核线"])
        self.assertEqual(
            d["跨种子复核"]["分歧"],
            {"共同末步": 260, "达复核线": {42: True, 142: True}},
        )
        z["runs"][3] = run("E6", (13,), 142)
        self.assertIsNone(r.review(z, NOW)["跨种子复核"]["分歧"]["达复核线"][42])

    def test_exclude_partial_and_do_not_combine_retries(self):
        incomplete = run("E9")
        incomplete.update(done=False, updates=260)
        z = report(incomplete, run("E8"), run("E2"))
        self.assertFalse(r.review(z, NOW)["各训练种子"][42]["对照"])
        z["runs"].append(run("E9", retry="_r1"))
        self.assertTrue(r.review(z, NOW)["各训练种子"][42]["对照"])
        z["runs"].append(run("E9", retry="_r2"))
        with self.assertRaises(ValueError):
            r.review(z, NOW)

    def test_malformed_completed_run(self):
        for field, value in (
            ("checked", False),
            ("updates", 519),
            ("checks", []),
            ("name", "故意污染"),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                r.review(report(run("E2") | {field: value}), NOW)
        for value in (31, -1, True, 1.5, "执行操作"):
            row = run("E2")
            row["checks"][2]["success"] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                r.review(report(row), NOW)

    def test_stale_or_final_never_triggers(self):
        z = report(run("E1"))
        self.assertEqual(r.review(z, NOW + 241)["状态"], "快照过期或时钟异常")
        self.assertEqual(r.review(z, r.END)["状态"], "已到截止或收尾")
        z["watchdog"]["timestamp"] -= 241
        self.assertEqual(r.review(z, NOW)["状态"], "状态待核验")
        z["state"]["stage"] = "预算收尾"
        self.assertEqual(r.review(z, NOW)["状态"], "已到截止或收尾")

    def test_no_untrusted_strings_in_output(self):
        z = report(run("E2"))
        z["state"]["text"] = "禁止回显"
        z["notices"] = [
            {
                "label": "choice6",
                "text": "第 6 轮，E8、E9，种子 42，每组 520 次。禁止回显",
            },
            {"label": "禁止回显", "text": "禁止回显"},
        ]
        out = r.review(z, NOW)
        self.assertNotIn("禁止回显", json.dumps(out, ensure_ascii=False))
        self.assertEqual(out["现有调度"]["选组"], [[6, "E8、E9", 42, 520]])

    def test_loss_signal_requires_same_source_and_success_drop(self):
        row = run("E2", (23, 17, 16))
        a = {"train_demo": 1, "val_demo": 1, "train_online": 1, "val_online": 1}
        b = a | {"train_demo": 0.95, "val_online": 1.05}
        row["checks"][2]["loss"] = a
        row["checks"][-1]["loss"] = b
        z = report(row)
        self.assertFalse(
            r.review(z, NOW)["各训练种子"][42]["E2长训130到520"]["达长训筛查线"]
        )
        b["val_demo"] = 1.1
        self.assertTrue(
            r.review(z, NOW)["各训练种子"][42]["E2长训130到520"]["达长训筛查线"]
        )

    def test_rank_honours_stored_order_and_waits_on_mismatch(self):
        z = report(
            run("E6"),
            run("E7"),
            run("E8", (15, 15, 13)),
            run("E9"),
            run("E2"),
            run("E10"),
            run("E1"),
        )
        self.assertIn("效率、分歧、专家", r.review(z, NOW)["下一步建议"])
        z["notices"] = [
            {"label": "choice8a", "text": "种子 142 依次复核分歧、效率和专家曝光对照。"}
        ]
        self.assertIn("分歧、效率、专家", r.review(z, NOW)["下一步建议"])
        z["state"] = {"stage": "训练与评估", "run": "E6_142_520"}
        z["runs"].append(run("E6", seed=142) | {"done": False, "updates": 35})
        self.assertEqual(r.review(z, NOW)["状态"], "状态待核验")
        z["watchdog"]["run"] = "E6_142_520"
        self.assertEqual(r.review(z, NOW)["状态"], "正常")

    def test_no_raw_input_in_error(self):
        for raw in (b"{", b'{"secret":"hidden","secret":1}', b"null", b" " * 2_000_001):
            with (
                patch.object(r.sys, "stdin", io.TextIOWrapper(io.BytesIO(raw))),
                redirect_stdout(io.StringIO()) as out,
            ):
                self.assertEqual(r.main(), 2)
                self.assertEqual(json.loads(out.getvalue())["状态"], "输入无效")
                self.assertNotIn("secret", out.getvalue())


if __name__ == "__main__":
    unittest.main()
