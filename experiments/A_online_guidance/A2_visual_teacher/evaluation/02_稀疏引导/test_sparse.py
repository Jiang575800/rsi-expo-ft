"""无网络、无 GPU 的稀疏引导实验回归。"""

import json
import tempfile
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path

import sparse as s


class Vec(list):
    def tolist(self):
        return list(self)


class Base:
    MAIN, PUT = s.MAIN, s.PUT
    Sensors = staticmethod(lambda env: env)
    frame_pair = staticmethod(lambda obs: f"外部和腕部-{obs}".encode())
    initial_key = staticmethod(lambda seed, init: Vec([seed, init, 0]))
    fingerprint = staticmethod(lambda env, obs: [env.init, obs, env.first_put])
    token_digest = staticmethod(lambda agent, obs, prompt: prompt)

    @staticmethod
    def sample(agent, key, obs, prompt):
        return [Vec([int(prompt == s.PUT)] + [0] * 6) for _ in range(5)], Vec([*key[:2], key[2] + 1])


class Env:
    def __init__(self, natural=240, guided=155):
        self.natural, self.guided = natural, guided

    def reset(self, init_id):
        self.t, self.init, self.first_put = 0, init_id, None
        return self.t

    def step(self, action):
        if self.first_put is None and action[0]:
            self.first_put = self.t
        self.t += 1
        done = self.t == (self.guided if self.first_put is not None else self.natural)
        return self.t, 0, done, self.t == 250 and not done

    def read(self, obs):
        placed = obs == (self.guided if self.first_put is not None else self.natural)
        high = self.first_put is not None and obs >= self.first_put + 48
        return dict(closed=True, placed=placed, bowl_height=0.12 if high else 0.1,
                    contact=high, double_contact=high)

    def close(self):
        pass


class Teacher:
    def __init__(self, times=None, errors=()):
        self.times = {36: 100} if times is None else times
        self.errors = errors
        self.calls = []

    def ask(self, init, seed, t, mode, frames):
        assert mode == "entry" and frames == [Base.frame_pair(t - n) for n in (20, 10, 0)]
        self.calls.append((init, seed, t))
        if t in self.errors:
            raise TimeoutError("该内容不得写入结果")
        return dict(choice="PUT" if self.times.get(init) == t else "MAIN", request_hash="模拟摘要")


class SparseTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name)
        redirect = redirect_stdout(StringIO())
        redirect.__enter__()
        self.addCleanup(redirect.__exit__, None, None, None)

    def test_boundary_failure_and_fixed(self):
        teacher = Teacher(errors=[85])
        r = s.rollout(Base, None, Env, 36, 42, "C", teacher=teacher, frames_dir=self.out)
        self.assertEqual(teacher.calls, [(36, 42, 85), (36, 42, 100)])
        self.assertEqual(r["decisions"][0]["status"], "failed")
        self.assertIsNone(r["decisions"][0]["choice"])
        self.assertNotIn("该内容", json.dumps(r, ensure_ascii=False))
        self.assertEqual(r["cut"], 100)
        self.assertEqual(r["put_steps"], 50)
        self.assertEqual(s._lift(r, 100), 50)
        self.assertEqual((self.out / "100-0.png").read_bytes(), Base.frame_pair(80))
        self.assertEqual([x["step"] for x in r["rows"] if x["prompt"] == s.PUT],
                         list(range(101, 151)))
        fixed = s.rollout(Base, None, Env, 36, 42, "B", planned=100)
        self.assertTrue(s.check_pair(r, fixed)["ok"])
        self.assertEqual(fixed["decisions"], [])
        self.assertEqual(fixed["step"], 155)

    def test_no_call_at_or_after_terminal(self):
        teacher = Teacher()
        for cap in (85, 100, 103):
            r = s.rollout(Base, None, Env, 36, 42, "C", teacher=teacher, cap=cap)
            self.assertEqual(r["end"], "预算截尾")
            self.assertEqual(r["put_steps"], max(0, cap - 100))
        self.assertEqual([q[2] for q in teacher.calls], [85, 85, 100])
        r = s.rollout(Base, None, lambda: Env(85), 48, 42, "B", planned=85)
        self.assertEqual((r["planned"], r["cut"], r["end"]), (85, None, "成功"))
        r = s.rollout(Base, None, lambda: Env(250), 48, 42, "A")
        self.assertEqual((r["step"], r["end"]), (250, "成功"))
        r = s.rollout(Base, None, lambda: Env(None), 48, 42, "A")
        self.assertEqual(r["end"], "超时")

    def test_full_resume_and_pair(self):
        teacher = Teacher(errors=[85])
        args = Base, None, Env, teacher, self.out, 42
        with self.assertRaises(InterruptedError):
            s.run_full(*args, pilot=True, before_episode=lambda e: e["completed"] < 4)
        self.assertEqual(len(teacher.calls), 7)
        folder = self.out / "pilot-42"
        self.assertTrue((folder / "plans.json").exists())
        self.assertFalse((folder / "summary.json").exists())
        summary = s.run_full(*args, pilot=True)
        self.assertEqual(len(teacher.calls), 7)
        self.assertEqual(summary["affected_by_failure"], [36, 48])
        self.assertEqual(summary["items"][0]["B"]["cut"], None)
        self.assertEqual(summary["items"][1]["B"]["cut"], 100)
        self.assertEqual(summary["lift"], {"n": 1, "50": {"A": 0, "C": 1}, "75": {"A": 0, "C": 1}})
        self.assertEqual(summary["plan_differences"], 2)
        self.assertEqual(summary["prefix_mismatches"], {"CA": [], "CB": [], "BA": []})
        self.assertEqual(summary, s.run_full(*args, pilot=True, before_episode=lambda e: False))
        self.assertEqual(summary, json.loads((folder / "summary.json").read_text()))
        self.assertEqual(len(teacher.calls), 7)

    def test_forced_break_in_episode(self):
        teacher = Teacher()
        original = teacher.ask

        def stop(init, seed, t, mode, frames):
            if t == 100:
                raise RuntimeError("预算硬中断")
            return original(init, seed, t, mode, frames)

        teacher.ask = stop
        with self.assertRaises(RuntimeError):
            s.run_full(Base, None, Env, teacher, self.out, 42, pilot=True)
        self.assertFalse((self.out / "pilot-42/episodes/0000-C.json").exists())
        teacher.ask = original
        result = s.run_full(Base, None, Env, teacher, self.out, 42, pilot=True)
        self.assertEqual(result["arms"]["C"]["replays"], 1)
        self.assertEqual(len(teacher.calls), 7)

    def test_prefix_and_key_not_silently_dropped(self):
        a = s.rollout(Base, None, Env, 36, 42, "A")
        c = s.rollout(Base, None, Env, 36, 42, "C", teacher=Teacher())
        self.assertEqual(s.check_pair(a, c)["shared_until"], 100)
        for section, i, field, issue in [("rows", 99, "state", "prefix"),
                                         ("blocks", 22, "key", "key"),
                                         ("blocks", 20, "tokens", "tokens")]:
            bad = deepcopy(c)
            bad[section][i][field] = a[section][i][field] if issue == "tokens" else "错位"
            self.assertIn(issue, s.check_pair(a, bad)["issues"])

    def test_whole_batches_and_seed_isolation(self):
        teacher = Teacher({i: 115 for i in range(20, 35)})
        args = Base, None, lambda: Env(None, 155), teacher, self.out
        summary = s.run_full(*args, 142)
        self.assertEqual(summary["completed"], 90)
        self.assertEqual(summary["queries"], 120)
        self.assertEqual(summary["comparisons"]["CA"]["rescued"], list(range(20, 35)))
        self.assertEqual(summary["comparisons"]["CB"]["net"], 0)
        self.assertEqual(summary["arms"]["C"]["put_steps"], 600)
        self.assertEqual(summary["arms"]["B"]["put_steps"], 600)
        self.assertFalse((self.out / "full-242").exists())
        self.assertEqual(s.run_full(*args, 242)["completed"], 90)
        self.assertEqual(len(teacher.calls), 240)

    def test_early_budget_censor_and_resume(self):
        teacher = Teacher(dict.fromkeys(range(14), 85))
        args = Base, None, lambda: Env(240, 115), teacher, self.out, 342
        with self.assertRaises(InterruptedError):
            s.run_early(*args, before_episode=lambda e: e["steps"] < 800)
        summary = s.run_early(*args)
        self.assertEqual(summary["steps"], 4400)
        self.assertEqual(summary["queries"], 19)
        self.assertEqual(len(teacher.calls), 19)
        self.assertEqual(summary["arms"]["A"]["censored_steps"], 40)
        self.assertEqual(summary["arms"]["C"]["censored_steps"], 15)
        self.assertEqual(summary["arms"]["C"]["halfway"], 9)
        self.assertEqual(summary["arms"]["C"]["second"], 230)
        self.assertEqual(summary["items"][14]["policy_seed"], 1342)
        self.assertEqual(summary["prefix_mismatches"], [])
        self.assertEqual(summary["net"], 10)
        self.assertEqual(summary, s.run_early(*args))

    def test_maximum_early_queries(self):
        teacher = Teacher({})
        summary = s.run_early(Base, None, lambda: Env(166), teacher, self.out, 342)
        self.assertEqual(summary["queries"], 65)
        self.assertEqual(len(teacher.calls), 65)


if __name__ == "__main__":
    unittest.main()
