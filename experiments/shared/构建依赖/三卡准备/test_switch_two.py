"""离线测试。所有调度与启动均由模拟对象接管。"""

from unittest.mock import patch
from pathlib import Path
import unittest, tempfile
import switch_two as s


def job(i, n, k, status):
    return dict(
        id=i, name=n, resources={"gpu_count": k}, status=status, created_by="user"
    )


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.old = job(s.OLD, "rsi-task1-expo-cli37-1229", 3, "queued")
        self.new = job("1234", s.NAME, 2, "preparing")
        self.ok = job(s.CHECK, "check", 2, "succeeded")
        self.tmp = tempfile.TemporaryDirectory(
            dir=s.HERE.parent, prefix=".two-gpu-test-"
        )
        self.addCleanup(self.tmp.cleanup)
        self.enterContext(patch.object(s, "DEST", Path(self.tmp.name) / "trial"))
        self.enterContext(patch.object(s, "preflight"))
        self.cli = self.enterContext(patch.object(s, "cli", return_value="离线模拟"))
        self.read = self.enterContext(patch.object(s, "read"))
        self.run = self.enterContext(patch.object(s.sp, "run"))

    def successful_probe(self):
        self.enterContext(patch.object(s, "watch", return_value=self.ok))
        self.enterContext(patch.object(s, "eligible", return_value=True))

    def test_failed(self):
        self.read.return_value = job(s.CHECK, "check", 2, "failed")
        with self.assertRaises(RuntimeError):
            s.switch()
        self.cli.assert_not_called()

    def test_invalid_id(self):
        self.read.return_value = dict(self.ok, id="another")
        with self.assertRaises(RuntimeError):
            s.switch()
        self.cli.assert_not_called()

    def test_running(self):
        self.successful_probe()
        self.read.return_value = dict(self.old, status="running")
        with self.assertRaises(AssertionError):
            s.switch()
        self.cli.assert_not_called()

    def test_switch(self):
        self.successful_probe()
        self.read.side_effect = [self.old, self.new, self.old]
        s.switch()
        self.assertEqual(self.run.call_count, 4)
        self.assertEqual(
            [i.args[0] for i in self.cli.call_args_list], ["submit", "stop"]
        )
        args = self.cli.call_args_list[0].args
        self.assertEqual(args[args.index("--gpu-count") + 1], "2")
        self.assertEqual(self.cli.call_args_list[-1].args, ("stop", s.OLD))

    def test_race(self):
        self.successful_probe()
        self.read.side_effect = [
            self.old,
            self.new,
            dict(self.old, status="running"),
            self.new,
        ]
        with self.assertRaises(RuntimeError):
            s.switch()
        self.assertEqual(self.cli.call_args_list[-1].args, ("stop", self.new["id"]))

    def test_not_accepted(self):
        self.successful_probe()
        self.read.side_effect = [self.old, dict(self.new, status="failed")]
        with self.assertRaises(AssertionError):
            s.switch()
        self.assertEqual([i.args[0] for i in self.cli.call_args_list], ["submit"])
