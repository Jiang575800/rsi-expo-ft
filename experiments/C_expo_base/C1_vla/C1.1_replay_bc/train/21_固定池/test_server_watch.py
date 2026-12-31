"""本地模拟巡检决策，不启动作业，不访问 GPU、飞书或训练服务器。"""

import unittest
from unittest.mock import patch

import controller
import server_watch


class WatchDecisionTests(unittest.TestCase):
    def check(self, expected, **changes):
        # 缺省值恰好满足首次重启的条件，单独改变一个条件即可检验保护是否生效。
        state = dict(
            final=False,
            controller=False,
            workers=0,
            locked=False,
            gpu=False,
            missing_seconds=90,
            attempts=0,
            total=0,
            remaining=3600,
            stalled=False,
        )
        with self.subTest(**changes):
            self.assertEqual(server_watch.decide(**(state | changes)), expected)

    def test_final_precedes_restart_and_running(self):
        self.check("final", final=True)
        self.check(
            "final", final=True, controller=True, workers=1, locked=True, gpu=True
        )
        self.check("final", final=True, workers=1, gpu=None, remaining=-1)

    def test_live_controller_never_duplicate(self):
        self.check("running", controller=True)
        self.check("running", controller=True, workers=1, locked=True, gpu=True)
        self.check("stalled", controller=True, stalled=True, missing_seconds=7200)

    def test_orphan_including_before_first_gpu_allocation(self):
        self.check("orphan", workers=1)
        self.check("orphan", workers=2, locked=True, gpu=True)
        self.check("orphan", workers=1, gpu=None, missing_seconds=7200)

    def test_locks_and_gpu_must_be_clear(self):
        self.check("locked", locked=True)
        self.check("locked", locked=True, gpu=None)
        self.check("unknown", gpu=None)
        self.check("busy", gpu=True)

    def test_retry_window_and_limits(self):
        self.check("wait", missing_seconds=89.999)
        self.check("restart", missing_seconds=90)
        self.check("wait", attempts=1, total=1, missing_seconds=0)
        self.check("wait", attempts=1, total=1, missing_seconds=179.999)
        self.check("restart", attempts=1, total=4, missing_seconds=180)
        self.check("limit", attempts=2, total=2, missing_seconds=7200)
        self.check("limit", attempts=0, total=5, missing_seconds=7200)

    def test_no_restart_when_budget_is_tight(self):
        self.check("budget", remaining=-1)
        self.check("budget", remaining=540, missing_seconds=0)
        self.check("budget", remaining=540)
        self.check("restart", remaining=540.001)

    def test_recovery_does_not_repeat_while_starting(self):
        self.check("restart")
        self.check("wait", attempts=1, total=1, missing_seconds=0)
        self.check("locked", attempts=1, total=1, locked=True, missing_seconds=190)
        self.check("running", attempts=1, total=1, controller=True, missing_seconds=240)


class WorkerIdentityTests(unittest.TestCase):
    def test_pid_reuse_wrong_group_and_dead_worker(self):
        pid, birth = 12001, 9981
        for row in (
            ("S", 1, pid, birth + 1),
            ("S", 1, pid + 1, birth),
            ("Z", 1, pid, birth),
            None,
        ):
            with self.subTest(row=row), patch.object(
                controller, "proc", return_value=row
            ) as proc:
                self.assertFalse(server_watch.owned(pid, birth, "E9_42_520"))
                proc.assert_any_call(pid)


if __name__ == "__main__":
    unittest.main()
