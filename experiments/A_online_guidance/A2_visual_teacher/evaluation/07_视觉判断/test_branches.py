"""离线单元测试。以小型假环境调用原版 rollout，不使用 GPU 或模型服务。"""
from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import branches as b

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "在线引导单卡-20261221"))
import stage_model as sm
import stage_run as sr


class Words(list):
    def tolist(self):
        return list(self)


class Base:
    initial_key = staticmethod(lambda seed, i: Words([seed, i]))
    token_digest = staticmethod(lambda agent, obs, cmd: cmd)
    fingerprint = staticmethod(lambda env, obs: [obs, env.last])

    @staticmethod
    def sample(agent, key, obs, prompt):
        return [Words([int(prompt == sr.NEXT[1])] + [0] * 6) for _ in range(5)], Words([key[0], key[1] + 1])


class Env:
    def __init__(self):
        self._sim = SimpleNamespace(env=self)
        self.parsed_problem = {"goal_state": sr.GOALS[1]}

    def reset(self, init_id):
        self.k = self.last = 0
        return self.k

    def step(self, act):
        self.k += 1
        self.last = act[0]
        return self.k, 0, self.k == 85, False

    def _eval_predicate(self, goal):
        return self.k >= (60 if goal == sr.GOALS[1][0] else 85)

    def close(self):
        pass


class TestBranch(unittest.TestCase):
    def setUp(self):
        np = SimpleNamespace(asarray=lambda x, dtype: Words(x), uint32=int)
        mock = patch.dict(sys.modules, numpy=np)
        mock.start()
        self.addCleanup(mock.stop)
        self.model = Base, None, Env
        self.cfg = SimpleNamespace(task_id=1, eval_max_episode_steps=250, main_command=sm.s.MAIN)
        self.a = sr.rollout(self.model, self.cfg, b.SEED, 20)
        self.archive = {20: (self.a, {"S": {"cut": 65}, "M": {"cut": 75}})}
        self.plan = dict(init=20, cut=30, seed=b.SEED)

    def test_filter(self):
        self.assertEqual(b.validate([self.plan], self.archive), {20: 30})
        for t in (None, 0, 4, 65, 75, 85):
            with self.assertRaises(ValueError):
                b.validate([dict(self.plan, cut=t)], self.archive)
        with self.assertRaises(ValueError):
            b.validate([self.plan] * 2, self.archive)

    def test_detect_drift(self):
        for part, idx, key, value in (("rows", 2, "state", []), ("rows", 30, "action", [0.001] * 7),
                                      ("blocks", 6, "tokens", "错误")):
            a = deepcopy(self.a)
            a[part][idx][key] = value
            with self.assertRaises(ValueError):
                b.checked_rollout(sr, self.cfg, self.model, a, 30)

    def test_resume(self):
        with TemporaryDirectory() as temp, patch.object(b, "HERE", Path(temp)), \
                patch.object(b, "load", return_value=(sm, sr, self.cfg, self.archive)), \
                patch.object(sm, "build", return_value=self.model) as build, \
                patch.dict(b.os.environ, CUDA_VISIBLE_DEVICES="1", MUJOCO_EGL_DEVICE_ID="1"):
            sm.s._atomic(b.HERE / "decisions.json", [self.plan])
            for _ in range(2):
                b.main()
            build.assert_called_once_with(1)
            got = sm.s._read(b.HERE / "result/20.json")
            self.assertEqual((got["step"], got["success"], got["closed_at_cut"]), (85, True, False))
            detail = sm.s._read(b.HERE / "detail/20.json")
            self.assertEqual(detail["trajectory"]["blocks"][16]["prompt"], sm.s.MAIN)
            detail["trajectory"]["blocks"][7]["key"] = [1, 2]
            with self.assertRaises(ValueError):
                b.verify(sr, self.cfg, self.a, 30, detail)


if __name__ == "__main__":
    unittest.main()
