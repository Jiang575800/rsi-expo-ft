"""核验通过与拒绝均用历史真实轨迹做回归测试，测试数据不写入训练池。"""

from pathlib import Path
import unittest, json, zipfile
from rules import audit, choose, sha

ROOT = Path(__file__).resolve().parent.parent / "任务1三阶段Agent-20261228/回执"


def historical(i):
    with zipfile.ZipFile(ROOT / "records.zip") as z:
        raw = z.read(f"guided-{i}.json")
    d = json.loads(raw)
    d.update(n=d["step"], i=i, e=i, mode="train")
    for j, x in enumerate(d["rows"], 1):
        x.update(
            terminal=j == d["step"],
            reward=int(j == d["step"] and d["success"]),
            cmd="MAIN" if "and" in x["prompt"] else "PUT",
        )
    ans = json.loads((ROOT / f"new{i}-evidence.json").read_bytes())
    return d, ans, sha(raw)


class Rules(unittest.TestCase):
    def test_partial_is_not_full(self):
        d, a, h = historical(9)
        r = audit(d, a, h)
        self.assertEqual(
            [(w["label"], w["success"]) for w in r["windows"]], [("CLOSE", False)]
        )
        self.assertFalse(any(v["reward"] for v in d["rows"]))
        self.assertFalse(r["events"][1]["valid"])

    def test_incomplete(self):
        self.assertFalse(audit(*historical(12))["windows"])
        self.assertEqual(
            [x["label"] for x in audit(*historical(6))["windows"]], ["PUT"]
        )

    def test_real_actions(self):
        d, a, h = historical(8)
        r = audit(d, a, h)
        self.assertEqual(
            [(x["first"], x["last"]) for x in r["windows"]], [(55, 64), (190, 199)]
        )
        self.assertTrue(all(w["online"] == ["MAIN"] for w in r["windows"]))

    def test_both_sources(self):
        pool = {w["id"]: w for e in (5, 8, 9) for w in audit(*historical(e))["windows"]}
        selected = choose(pool, [])
        self.assertEqual(selected, ["9-CLOSE", "5-PUT"])
        self.assertEqual(choose(pool, selected), ["9-CLOSE", "8-PUT"])

    def test_invalid_label(self):
        d, a, h = historical(8)
        a["events"][0]["evidence"] = 73
        self.assertFalse(audit(d, a, h)["events"][0]["valid"])

    def test_wrong_trajectory(self):
        d, a, h = historical(8)
        with self.assertRaises(AssertionError):
            audit(d, a, h + "changed")

    def test_false_reward(self):
        d, a, h = historical(9)
        d["rows"][-1]["reward"] = 1.0
        with self.assertRaises(AssertionError):
            audit(d, a, h)

    def test_only_combined(self):
        self.assertEqual(choose({}, []), [])
        pool = {w["id"]: w for w in audit(*historical(8))["windows"]}
        self.assertEqual(choose(pool, []), ["8-CLOSE", "8-PUT"])


if __name__ == "__main__":
    unittest.main()
