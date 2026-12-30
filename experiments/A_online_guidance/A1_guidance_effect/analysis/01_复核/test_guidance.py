"""只用标准库模拟 Sol、环境和策略，验证询问时机、切换、配对与截尾。"""

import hashlib
import unittest
from copy import deepcopy

import guidance as g


class Vector(list):
    def tolist(self):
        return list(self)


class FakeBase:
    PUT = "put the black bowl on top of the cabinet"
    MAIN = g.MAIN

    @staticmethod
    def frame_pair(obs):
        return f"双视角-{obs}".encode()

    Sensors = staticmethod(lambda env: env)
    fingerprint = staticmethod(lambda env, obs: (obs, env.height()))
    initial_key = staticmethod(lambda seed, init: Vector([seed, init, 0]))
    token_digest = staticmethod(lambda agent, obs, prompt: prompt)

    @classmethod
    def sample(cls, agent, key, obs, prompt):
        actions = [Vector([int(prompt == cls.PUT)] + [0] * 6) for _ in range(5)]
        return actions, Vector([key[0], key[1], key[2] + 1])


class Env:
    frame_pair = staticmethod(FakeBase.frame_pair)

    def __init__(self, high=(), blocked=(), done_at=None):
        self.high, self.blocked, self.done_at = high, blocked, done_at

    def reset(self, init_id):
        self.step_id = 0
        return 0

    def height(self):
        return 0.12 if self.step_id in self.high else 0.10

    def read(self, obs):
        return {
            "closed": True,
            "placed": obs == self.done_at,
            "distance": 0.3,
            "double_contact": False,
            "hand_has_contact": obs in self.blocked,
            "cabinet_contact": False,
            "bowl_height": self.height(),
        }

    def step(self, action):
        self.step_id += 1
        done = self.step_id == self.done_at
        return self.step_id, int(done), done, self.step_id == 250 and not done

    def close(self):
        pass


class FakeTeacher:
    """按预设时刻作答，同时检查只收到三个已观测时刻的双视角。"""

    def __init__(self, entry=75, stop=None):
        self.entry = entry
        self.stop = stop
        self.calls = []

    def ask(self, init, seed, step, mode, frames):
        frames = list(frames)
        if frames != [FakeBase.frame_pair(t) for t in (step - 20, step - 10, step)]:
            raise AssertionError(f"第 {step} 步的三帧不对齐")
        if mode not in ("entry", "review"):
            raise AssertionError(f"未知询问类型 {mode}")
        self.calls.append((step, mode))
        put = (
            (self.entry is not None and step >= self.entry)
            if mode == "entry"
            else step != self.stop
        )
        digest = hashlib.sha256(
            repr((init, seed, step, mode, frames)).encode()
        ).hexdigest()
        return {
            "choice": "PUT" if put else "MAIN",
            "step": step,
            "mode": mode,
            "request_hash": digest,
        }


def simulate(arm, cap=250, init=0, seed=31, **kwargs):
    teacher = kwargs.pop("teacher", FakeTeacher())
    return g.rollout(
        FakeBase, None, lambda: Env(**kwargs), init, seed, arm, teacher=teacher, cap=cap
    )


class GuidanceTest(unittest.TestCase):
    def test_exact_boundaries(self):
        for arm, cut, duration, calls in [
            ("A", None, 0, []),
            ("B", 75, 50, [(75, "entry")]),
            ("C", 75, 100, [(75, "entry"), (125, "review"), (150, "review")]),
            ("T", 100, 50, [(100, "entry")]),
        ]:
            with self.subTest(arm=arm):
                teacher = FakeTeacher()
                run = simulate(arm, teacher=teacher)
                self.assertEqual(teacher.calls, calls)
                self.assertEqual(
                    [(r["step"], r["mode"]) for r in run["decisions"]], calls
                )
                self.assertEqual(run["cut"], cut)
                self.assertEqual(g.describe(run)["短令步数"], duration)
                put = [r["step"] for r in run["rows"] if r["prompt"] == FakeBase.PUT]
                self.assertEqual(
                    put, [] if cut is None else list(range(cut + 1, cut + duration + 1))
                )

    def test_refusal_and_no_retry_for_fixed_check(self):
        group = {}
        for arm in "ABCT":
            teacher = FakeTeacher(entry=None)
            group[arm] = simulate(arm, teacher=teacher)
            steps = {"A": [], "T": [100]}.get(arm, [75, 100, 125, 150, 175])
            self.assertEqual(teacher.calls, [(t, "entry") for t in steps])
            self.assertIsNone(group[arm]["cut"])
            self.assertEqual(g.describe(group[arm])["短令步数"], 0)
        g.verify(group)

    def test_delay_then_early_return(self):
        for stop, duration in [(175, 50), (200, 75), (None, 100)]:
            with self.subTest(stop=stop):
                teacher = FakeTeacher(entry=125, stop=stop)
                run = simulate("C", teacher=teacher)
                self.assertEqual(run["cut"], 125)
                reviews = [175] if duration == 50 else [175, 200]
                self.assertEqual(
                    teacher.calls,
                    [(t, "entry") for t in (75, 100, 125)]
                    + [(t, "review") for t in reviews],
                )
                put = [b["step"] for b in run["blocks"] if b["prompt"] == FakeBase.PUT]
                self.assertEqual(put, list(range(125, 125 + duration, 5)))

    def test_lift_is_diagnostic(self):
        for high, confirmed in [([100, 101, 103, 104], None), ([100, 101, 102], 102)]:
            run = simulate("C", high=high)
            self.assertEqual(g.describe(run)["抬升确认步"], confirmed)
            self.assertEqual(g.describe(run)["短令步数"], 100)

    def test_no_call_at_terminal_step(self):
        self.assertIsNone(simulate("T", cap=100)["cut"])
        self.assertEqual(g.describe(simulate("T", cap=103))["短令步数"], 3)
        for kwargs in ({"cap": 125}, {"done_at": 125}):
            teacher = FakeTeacher()
            run = simulate("C", teacher=teacher, **kwargs)
            self.assertEqual(teacher.calls, [(75, "entry")])
            self.assertEqual(g.describe(run)["短令步数"], 50)

    def test_verify(self):
        group = {arm: simulate(arm) for arm in "ABCT"}
        g.verify(group)
        for arm, seq, index, field in [
            ("A", "blocks", 45, "key"),
            ("B", "blocks", 0, "tokens"),
            ("C", "rows", 124, "action"),
            ("T", "rows", 99, "state"),
            ("C", "decisions", 0, "request_hash"),
            ("B", "decisions", 0, "choice"),
        ]:
            with self.subTest(field=field):
                bad = deepcopy(group)
                bad[arm][seq][index][field] = "错误"
                with self.assertRaises(ValueError):
                    g.verify(bad)
        group["C"]["blocks"][15]["tokens"] = FakeBase.MAIN
        with self.assertRaises(ValueError):
            g.verify(group)

    def test_identical_prefix_and_trigger(self):
        group = {arm: simulate(arm, teacher=FakeTeacher(stop=125)) for arm in "BC"}
        g.verify(group)
        self.assertEqual(group["B"]["decisions"][0], group["C"]["decisions"][0])
        group["B"]["rows"][201]["state"] = "后续不一致"
        with self.assertRaises(ValueError):
            g.verify(group)
        with self.assertRaises(ValueError):
            g.verify(
                {"B": simulate("B"), "C": simulate("C", teacher=FakeTeacher(entry=100))}
            )

    def test_unequal_caps_without_cut(self):
        g.verify({"B": simulate("B", cap=73), "C": simulate("C", cap=68)})
        g.verify({"B": simulate("B", cap=99), "C": simulate("C", cap=75)})

    def test_collect(self):
        saved = []

        def one(init, seed, arm, cap):
            return simulate(arm, cap, init, seed, done_at=200 if arm == "C" else None)

        result = g.collect(42, one, lambda n, group: saved.append(group))
        for arm in "ABCT":
            self.assertEqual(sum(x[arm]["step"] for x in saved if arm in x), 2200)
        self.assertEqual(result["A"]["截尾步"], 200)
        self.assertEqual(result["A"]["完整局"], 8)
        self.assertIsNone(result["A"]["首条成功步"])
        self.assertEqual(result["C"]["截尾步"], 0)
        self.assertEqual(result["C"]["成功累计步"], list(range(200, 2201, 200)))
        self.assertEqual(saved[8]["B"]["end"], "预算截尾")
        self.assertEqual(saved[-1]["C"]["end"], "成功")
        with self.assertRaises(ValueError):
            g.paired_summary([{k: g.describe(v) for k, v in saved[8].items()}])

    def test_overrun_not_saved(self):
        saved = []
        with self.assertRaises(ValueError):
            g.collect(
                42,
                lambda i, s, arm, cap: simulate(arm, 250, i, s),
                lambda n, group: saved.append(group),
            )
        self.assertEqual(len(saved), 8)


if __name__ == "__main__":
    unittest.main()
