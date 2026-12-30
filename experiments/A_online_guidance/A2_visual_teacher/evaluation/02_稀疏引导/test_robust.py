"""仅用 CPU 复核前缀、动作种子与抬升边界。"""

import json
import unittest
from copy import deepcopy
from pathlib import Path

import robust
import sparse
from test_sparse import Base, Env, Teacher


HISTORY = Path(__file__).resolve().parents[4] / "raw/data/RSI在线引导2026-12-19/零API/分支结果"


class Trace(Base):
    @staticmethod
    def sample(agent, key, obs, prompt):
        agent.append((obs, key.tolist(), prompt))
        return Base.sample(agent, key, obs, prompt)


class RobustTest(unittest.TestCase):
    def setUp(self):
        self.teacher = Teacher()
        self.c = sparse.rollout(Base, None, Env, 36, 42, "C", teacher=self.teacher)
        self.history = dict(snapshot=dict(init_id=36, policy_seed=42, env_seed=42, step=100,
            actions=[r["action"] for r in self.c["rows"][:100]], fingerprint=self.c["cut_state"]))

    def test_common_noise_and_cut(self):
        copy = deepcopy(self.c)
        a, b = [], []
        main = robust.repeat(Trace, a, Env, self.c, 999, "MAIN")
        put = robust.repeat(Trace, b, Env, self.c, 999, "PUT")
        self.assertEqual(a[0][:2], (100, [999, 36, 0]))
        self.assertEqual([x[:2] for x in a[:len(b)]], [y[:2] for y in b])
        self.assertEqual([x[2] for x in b], [Base.PUT]*10 + [Base.MAIN])
        self.assertEqual((main["put_steps"], main["end_step"], main["lift50"]), (0, 240, False))
        self.assertEqual((put["put_steps"], put["end_step"], put["lift_step"]), (50, 155, 50))
        self.assertTrue(put["lift50"] and put["lift75"] and put["success"] and put["placed"])
        self.assertEqual(put["key"], main["key"])
        self.assertEqual(put["cut_state"], main["cut_state"])
        self.assertNotEqual(put["tokens"], main["tokens"])
        self.assertEqual(self.c, copy)
        self.assertEqual(len(self.teacher.calls), 2)
        self.assertEqual((put["updates"], put["teacher_calls"]), (0, 0))
        json.dumps(put, allow_nan=False)

    def test_minimal_and_snapshot(self):
        minimal = dict(init=36, seed=42, cut=100,
            rows=[dict(action=r["action"], state=r["state"]) for r in self.c["rows"][:100]])
        results = [robust.repeat(Base, None, Env, s, 111, "PUT")
                   for s in (minimal, self.history, {**minimal, **self.history})]
        self.assertEqual(results[0], results[1])
        self.assertEqual(results[0], results[2])
        other = robust.repeat(Base, None, Env, self.history, 222, "PUT")
        self.assertNotEqual(other["key"], results[0]["key"])
        self.assertEqual(other["prefix_sha256"], results[0]["prefix_sha256"])

    def test_clipping_and_lifts(self):
        class Later(Env):
            def __init__(self):
                super().__init__(guided=300)

            def read(self, obs):
                row = super().read(obs)
                row["bowl_height"] = 0.12 if obs in (101, 102, 173, 174, 175) else 0.1
                return row

        r = robust.repeat(Base, None, Later, self.history, 55, "PUT", 75)
        self.assertEqual((r["lift_step"], r["lift50"], r["lift75"]), (75, False, True))
        self.assertEqual((r["put_steps"], r["end_step"], r["success"]), (75, 250, False))
        early = robust.repeat(Base, None, lambda: Env(guided=117), self.history, 55, "PUT", 75)
        self.assertEqual((early["put_steps"], early["end_step"], early["success"]), (17, 117, True))

    def test_invalid(self):
        for name, value in (("cut", None), ("cut", 101), ("cut_state", "错位"), ("decisions", [])):
            with self.assertRaises(ValueError):
                robust.repeat(Base, None, Env, {**self.c, name: value}, 888, "PUT")
        for name, value in (("fingerprint", "错位"), ("step", 105), ("env_seed", 0),
                            ("prefix_sha256", "错位")):
            with self.assertRaises(ValueError):
                robust.repeat(Base, None, Env, dict(snapshot={**self.history["snapshot"], name: value}),
                              888, "PUT")
        for extra in ((1, "PUT", 4), (1, "PUT", 0), (-1, "MAIN", 50), (1, "C", 50)):
            with self.assertRaises(ValueError):
                robust.repeat(Base, None, Env, self.c, *extra)
        with self.assertRaises(ValueError):
            robust.repeat(Base, None, lambda: Env(natural=99), self.c, 123, "MAIN")

    @unittest.skipUnless(HISTORY.is_dir(), "本地历史前缀未挂载")
    def test_14_prefixes(self):
        entries = [robust.prefix(json.loads(p.read_bytes())) for p in HISTORY.glob("*.json")]
        self.assertEqual(len({r[0] for r in entries}), 14)
        self.assertTrue(all(r[1] == 42 and len(r[3]) == r[2] and r[6] is None for r in entries))


if __name__ == "__main__":
    unittest.main()
