"""重置一次动作噪声后的主令续跑与同键分支 CPU 测试。"""

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock, patch
import sys
import unittest

import sparse as s
from test_sparse import Base, Env, Vec
from timing_branch import branch
from timing_prefix import continue_main


class SeededEnv(Env):
    def reset(self, init_id):
        self.sum = 0
        return super().reset(init_id)

    def step(self, action):
        self.sum += int(action[1] * 2)
        self.natural = 113 if action[1] < 0 else 199
        return super().step(action)


class SeededBase(Base):
    @staticmethod
    def fingerprint(env, obs):
        return [env.init, obs, env.first_put, env.sum]

    @staticmethod
    def sample(agent, key, obs, prompt):
        agent.append((obs, key.tolist(), prompt))
        moves, key2 = Base.sample(agent, key, obs, prompt)
        for action in moves:
            action[1] = -0.5 if key[0] == 142 else 0.5
        return moves, key2


class ContinueTest(unittest.TestCase):
    def setUp(self):
        self.orig = s.rollout(SeededBase, [], SeededEnv, 36, 142, "A")

    def test_only_one_reset_and_one_agent(self):
        before = deepcopy(self.orig)
        actor = []
        with patch.object(SeededBase, "initial_key", wraps=Base.initial_key) as key:
            a = continue_main(SeededBase, actor, SeededEnv, self.orig, 100, 242)
        key.assert_called_once_with(242, 36)
        self.assertEqual((a["original_seed"], a["seed"], a["reset_at"]), (142, 242, 100))
        self.assertEqual((a["cut"], a["planned"], a["arm"]), (None, None, "A"))
        self.assertEqual((self.orig["step"], a["step"]), (113, 199))
        self.assertEqual(a["rows"][:100], self.orig["rows"][:100])
        self.assertEqual(a["blocks"][:20], self.orig["blocks"][:20])
        self.assertNotEqual(a["rows"][100]["state"], self.orig["rows"][100]["state"])
        self.assertEqual(actor, [(100 + 5*i, [242, 36, i], s.MAIN) for i in range(20)])
        a["rows"][0]["action"][0] = 5
        a["blocks"][0]["key"][0] = 8
        self.assertEqual(self.orig, before)

    def test_continue_then_branch(self):
        for cut, t in ((0, 0), (85, 85), (85, 100), (100, 145), (100, 200)):
            with self.subTest(cut=cut, t=t):
                a = continue_main(SeededBase, [], SeededEnv, self.orig, cut, 242)
                actor = []
                with patch.object(SeededBase, "initial_key", side_effect=AssertionError("拒绝再次重置")):
                    b = branch(SeededBase, actor, SeededEnv, a, t)
                self.assertTrue(s.check_pair(a, b)["ok"])
                if t < a["step"]:
                    self.assertEqual(actor[0], (t, [242, 36, (t - cut)//5], s.PUT))
                else:
                    self.assertFalse(actor)
                    self.assertIsNone(b["cut"])

    def test_action_arrays_and_timeout(self):
        class ArrayEnv(Env):
            def step(self, action):
                if not isinstance(action, Vec):
                    raise AssertionError("必须传入向量")
                return super().step(action)

        def factory():
            return ArrayEnv(natural=300)

        orig = s.rollout(Base, None, factory, 36, 142, "A")
        np = SimpleNamespace(float32=object(), asarray=Mock(side_effect=lambda x, dtype: Vec(x)))
        with patch.dict(sys.modules, {"numpy": np}):
            result = continue_main(Base, None, factory, orig, 245, 123)
        self.assertEqual(np.asarray.call_count, 250)
        self.assertTrue(all(c.kwargs["dtype"] is np.float32 for c in np.asarray.call_args_list))
        self.assertEqual((result["step"], result["success"], result["end"]), (250, False, "超时"))

    def test_invalid(self):
        for cut, seed in ((-5, 242), (63, 242), (113, 242), (120, 242), (85, 2**32), (85, True)):
            with self.assertRaises(ValueError):
                continue_main(SeededBase, [], SeededEnv, self.orig, cut, seed)
        for idx in (0, 43, 99):
            broken = deepcopy(self.orig)
            broken["rows"][idx]["state"] = "错位"
            with self.assertRaisesRegex(ValueError, "指纹"):
                continue_main(SeededBase, [], SeededEnv, broken, 100, 242)
        self.orig["start"] = "错位"
        with self.assertRaisesRegex(ValueError, "初态"):
            continue_main(SeededBase, [], SeededEnv, self.orig, 0, 242)


if __name__ == "__main__":
    unittest.main()
