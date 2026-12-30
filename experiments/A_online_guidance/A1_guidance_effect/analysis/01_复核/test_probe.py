"""使用真实历史指令、实行动作与物理读数来测试读取路径。没有模型推理。"""

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import guidance as g
import run_probe as probe
from test_guidance import Env, FakeBase, FakeTeacher, Vector, simulate


class Tape:
    """仅回放已观测的 A 或 B。若控制器发出不同指令，测试立即失败。"""

    def __init__(self, snapshot, branch):
        self.snapshot = snapshot
        self.branch = branch
        self.cut = snapshot["step"]
        self.log = branch["trajectory"]

    def reset(self, init_id):
        assert init_id == self.snapshot["init_id"]
        self.i = 0
        return 0

    def read(self, obs):
        if obs <= self.cut:
            return self.branch["initial_physics"]
        return {
            k: v
            for k, v in self.log[obs - self.cut - 1].items()
            if k not in ("step", "prompt", "action", "state")
        }

    def step(self, action):
        expected = (
            self.snapshot["actions"][self.i]
            if self.i < self.cut
            else self.log[self.i - self.cut]["action"]
        )
        assert list(action) == expected
        self.i += 1
        done = self.i == self.branch["step"] and self.branch["success"]
        return self.i, None, done, self.i == 250 and not done

    def close(self):
        pass


class Player(FakeBase):
    @staticmethod
    def fingerprint(env, obs):
        if obs == 0:
            return "开始"
        if obs == env.cut:
            return env.snapshot["fingerprint"]
        return env.log[obs - env.cut - 1]["state"]

    @staticmethod
    def sample(agent, key, obs, prompt):
        j = (obs - agent.cut) // g.BLOCK
        keys = agent.branch["keys"]
        assert key.tolist() == keys[j]
        chunk = agent.log[j * g.BLOCK : (j + 1) * g.BLOCK]
        assert all(row["prompt"] == prompt for row in chunk)
        return (
            [Vector(row["action"]) for row in chunk] + [None] * (g.BLOCK - len(chunk)),
            Vector(keys[j + 1] if j + 1 < len(keys) else []),
        )


class ProbeTest(unittest.TestCase):
    def test_tape_replay(self):
        arrays = SimpleNamespace(
            asarray=lambda arr, dtype: Vector(arr), uint32=int, float32=float
        )
        modules = {
            "jax": SimpleNamespace(numpy=arrays),
            "jax.numpy": arrays,
            "numpy": arrays,
        }
        with patch.dict(sys.modules, modules):
            for snap in probe.snapshots(probe.SOURCE):
                record = json.loads(
                    (
                        probe.SOURCE / "分支结果" / (snap["candidate"] + ".json")
                    ).read_text()
                )
                pair = {}
                for arm in "AB":
                    tape = Tape(snap, record[arm])
                    run = g.rollout(
                        Player,
                        tape,
                        lambda tape=tape: tape,
                        snap["init_id"],
                        42,
                        arm,
                        snapshot=snap,
                        teacher=FakeTeacher(entry=0),
                    )
                    self.assertEqual(run["rows"], tape.log)
                    self.assertEqual(run["success"], record[arm]["success"])
                    pair[arm] = run
                g.verify(pair)

    def test_locked_plan(self):
        plan = probe.plan(probe.SOURCE)
        self.assertEqual(len(plan["封存初态"]), 14)
        self.assertEqual(plan["模型"], "gpt-6.2-sol")
        self.assertEqual(plan["推理强度"], "low")
        self.assertEqual(plan["各阶段教师调用上限"]["panel"], 24)

    def test_detect_wrong_commands_and_short_t_prefix(self):
        a, t = simulate("A"), simulate("T")
        t["rows"][96]["state"] = "差异"
        with self.assertRaises(ValueError):
            g.verify({"A": a, "T": t})
        bad = {arm: simulate(arm) for arm in "BC"}
        for v in bad.values():
            for row in v["rows"] + v["blocks"]:
                row["prompt"] = g.MAIN
        with self.assertRaises(ValueError):
            g.verify(bad)

    def test_locked_denominators(self):
        arrays = SimpleNamespace(
            asarray=lambda arr, dtype: Vector(arr), uint32=int, float32=float
        )
        modules = {
            "jax": SimpleNamespace(numpy=arrays),
            "jax.numpy": arrays,
            "numpy": arrays,
        }

        class Base(FakeBase):
            WEIGHTS = "单测替身"
            write = staticmethod(lambda path, payload: None)

        records = probe.snapshots(probe.SOURCE)
        for snap in records:
            snap["key"] = [42, snap["init_id"], snap["step"] // 5]
            snap["fingerprint"] = (snap["step"], 0.1)
        teacher = FakeTeacher(entry=None)
        teacher.stats = lambda: {"判断次数": len(teacher.calls)}
        with (
            patch.dict(sys.modules, modules),
            TemporaryDirectory() as tmp,
            patch("builtins.print"),
        ):
            result = probe.run_stage(
                Base, "locked", None, Env, Path(tmp), records, None, teacher
            )["结果"]
        self.assertEqual(result["汇总"]["整局分母"], 14)
        self.assertEqual(result["汇总"]["B"]["50步内持续抬升"], [0, 14])
        self.assertEqual(result["汇总"]["C"]["100步内持续抬升"], [0, 13])
        self.assertEqual(result["人工明确停滞"]["整局分母"], 10)
        self.assertIsNone(result["明确停滞且实际介入"])
        self.assertEqual(result["汇总"]["触发数"], 0)

    def test_no_fallback(self):
        with self.assertRaisesRegex(ValueError, "视觉教师"):
            g.rollout(FakeBase, None, Env, 21, 42, "B")

    def test_all_synthetic(self):
        class Base(FakeBase):
            WEIGHTS = "单测替身"

            @staticmethod
            def write(path, payload):
                path.parent.mkdir(exist_ok=True)
                path.write_text(json.dumps(payload, ensure_ascii=False))

        with TemporaryDirectory() as tmp, patch("builtins.print"):
            teacher = FakeTeacher()
            teacher.stats = lambda: {"判断次数": len(teacher.calls)}
            stats = probe.run_stage(
                Base, "all-142", None, Env, Path(tmp), [], None, teacher
            )
            self.assertEqual(stats["判断次数"], 120)
            self.assertEqual(stats["结果"]["汇总"]["A"]["50步内持续抬升"], [0, 30])
            self.assertEqual(stats["结果"]["汇总"]["整局分母"], 30)
            self.assertEqual(stats["结果"]["汇总"]["C"]["短令步数"], 3000)
            self.assertEqual(len(list(Path(tmp, "分支").glob("*.json"))), 30)


if __name__ == "__main__":
    unittest.main()
