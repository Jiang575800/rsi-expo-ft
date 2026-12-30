"""CPU 对照。以从头运行的同切点 B 为参照，核对复演分支的逐步记录。"""

import unittest
from copy import deepcopy
from unittest.mock import Mock, patch

import sparse as s
from test_sparse import Base, Env
from timing_branch import branch


def baseline(factory=Env):
    return s.rollout(Base, None, factory, 36, 142, "A")


def data(run):
    return {key: value for key, value in run.items() if key != "seconds"}


class TimingBranchTest(unittest.TestCase):
    def test_full_rollout_equivalence(self):
        a = baseline()
        original = deepcopy(a)
        for t in (0, 85, 100, 150, 200, 235, 240, 245):
            with self.subTest(t=t):
                expected = s.rollout(Base, None, Env, 36, 142, "B", planned=t)
                with patch.object(Base, "initial_key", side_effect=AssertionError("不得重置")):
                    b = branch(Base, None, Env, a, t)
                self.assertEqual(data(b), data(expected))
                self.assertTrue(s.check_pair(a, b)["ok"])
                self.assertEqual(a, original)
                if t == 0:
                    self.assertEqual(b["cut_state"], a["start"])
                    self.assertEqual(b["height"], a["origin"]["bowl_height"])

    def test_global_keys_beyond_shorter_baseline(self):
        factory = lambda: Env(natural=93, guided=194)
        a = baseline(factory)
        with patch.object(Base, "sample", wraps=Base.sample) as sample:
            b = branch(Base, None, factory, a, 85)
        self.assertEqual((b["step"], b["success"], b["put_steps"]), (194, True, 50))
        calls = [call.args for call in sample.call_args_list]
        self.assertEqual([obs for _, _, obs, _ in calls], list(range(85, 194, 5)))
        self.assertEqual(calls[0][1].tolist(), a["blocks"][17]["key"])
        self.assertEqual([x["key"] for x in b["blocks"]],
                         [[142, 36, k] for k in range(len(b["blocks"]))])
        self.assertEqual([p for _, _, _, p in calls], [s.PUT]*10 + [s.MAIN]*12)
        self.assertEqual(b["rows"][:85], a["rows"][:85])
        b["rows"][0]["action"][0] = 9
        self.assertEqual(a["rows"][0]["action"][0], 0)

    def test_terminated_baseline_does_not_replay(self):
        for n in (93, 100, 250, 300):
            a = baseline(lambda: Env(natural=n))
            for t in (a["step"], 250):
                factory = Mock(side_effect=AssertionError("已结束的基线不应启动环境"))
                b = branch(Base, None, factory, a, t)
                self.assertEqual((b["cut"], b["planned"], b["put_steps"]), (None, t, 0))
                self.assertEqual((b["success"], b["step"]), (a["success"], a["step"]))
                self.assertEqual(b["seconds"], 0)
                self.assertEqual(b["rows"], a["rows"])
                factory.assert_not_called()

    def test_truncated_intervention_and_timeout(self):
        for t, limit, expected in ((100, 103, 3), (100, 150, 50), (245, 300, 5)):
            factory = lambda: Env(natural=300, guided=limit)
            a = baseline(factory)
            b = branch(Base, None, factory, a, t)
            self.assertEqual((b["put_steps"], b["step"]), (expected, min(limit, 250)))
            self.assertEqual(b["end"], "成功" if limit <= 250 else "超时")

    def test_strict_replay_and_noise(self):
        for i in (0, 23, 84):
            a = baseline()
            a["rows"][i]["state"] = "被改动"
            with self.assertRaisesRegex(ValueError, "指纹"):
                branch(Base, None, Env, a, 85)
        a = baseline()
        a["blocks"][19]["key"][2] += 1
        with self.assertRaisesRegex(ValueError, "随机键"):
            branch(Base, None, Env, a, 85)
        with self.assertRaisesRegex(ValueError, "提前结束"):
            branch(Base, None, lambda: Env(natural=77), baseline(), 85)
        with patch.object(Base, "token_digest", return_value=s.MAIN):
            with self.assertRaisesRegex(ValueError, "配对失败"):
                branch(Base, None, Env, baseline(), 85)

    def test_refuse_wrong_input(self):
        a = baseline()
        for t in (True, -5, 2, 85.0):
            with self.assertRaises(ValueError):
                branch(Base, None, Env, a, t)
        for bad in ({**a, "arm": "B"}, {**a, "blocks": a["blocks"][:-1]},
                    s.rollout(Base, None, Env, 36, 142, "A", cap=50)):
            with self.assertRaises(ValueError):
                branch(Base, None, Env, bad, 35)


if __name__ == "__main__":
    unittest.main()
