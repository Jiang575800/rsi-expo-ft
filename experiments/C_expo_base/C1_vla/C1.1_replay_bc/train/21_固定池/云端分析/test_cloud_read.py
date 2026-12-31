"""无网络测试。只用伪造回执，不会触发实际登录或提交训练。"""

import hashlib
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cloud_read as c


class AccessTests(unittest.TestCase):
    def test_command(self):
        with patch.object(
            c.subprocess,
            "run",
            return_value=subprocess.CompletedProcess([], 0, b"{}\nexit_code: 0\n"),
        ) as call:
            self.assertEqual(c.read_one(["trisol"], {}), b"{}")
            self.assertEqual(
                call.call_args.args[0],
                [
                    "trisol",
                    "train",
                    "exec",
                    "__RSI_JOB_PRIMARY__",
                    "--no-input",
                    "--team",
                    "__RSI_TEAM_PRIMARY__",
                    "--",
                    "cat",
                    "/trisol/output/rsi-task5-fixed-1216/巡检记录/待同步.json",
                ],
            )
            self.assertNotIn("shell", call.call_args.kwargs)

    def test_reject_args(self):
        with patch.object(c.subprocess, "run") as call:
            for args in ([], ["review", "other"], ["exec"], ["train", "stop"]):
                with self.assertRaises(RuntimeError):
                    c.main(args)
            call.assert_not_called()

    def test_refuse_response(self):
        for rc, data in [
            (1, b"{}"),
            (0, b""),
            (0, b"{}\nexit_code: 1"),
            (0, b"{}\n{}"),
            (0, b"X" * 2000001),
        ]:
            with patch.object(
                c.subprocess,
                "run",
                return_value=subprocess.CompletedProcess([], rc, data, b"REDACT"),
            ):
                with self.assertRaisesRegex(RuntimeError, "作业快照|读取回执") as err:
                    c.read_one(["trisol"], {})
                self.assertNotIn("REDACT", str(err.exception))

    def test_unavailable_service(self):
        with patch.object(
            c.subprocess, "run", return_value=subprocess.CompletedProcess([], 7, b"")
        ) as call:
            with self.assertRaises(RuntimeError):
                c.public_check()
            call.assert_called_once()

    def test_isolated_environment(self):
        with patch.dict(
            os.environ,
            dict(
                TRISOL_TOKEN="fake",
                TRISOL_API_URL="fake",
                VOUCH_CONFIG_DIR="/other",
                HTTPS_PROXY="example",
            ),
        ):
            env = c.private_env()
            self.assertNotIn("TRISOL_TOKEN", env)
            self.assertNotIn("TRISOL_API_URL", env)
            self.assertNotEqual(env["VOUCH_CONFIG_DIR"], "/other")
            self.assertEqual(env["HTTPS_PROXY"], "example")

    def test_refuse_wrong_digest(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(c, "arch", return_value="amd64"),
        ):
            f = Path(d) / "trisol"
            f.write_bytes(b"bad")
            with self.assertRaises(RuntimeError):
                c.checked(f)

    def test_old_stop(self):
        z = dict(
            utc=1797511500,
            expired=False,
            alive=True,
            state={"stage": "训练与评估", "run": "E9_42_520"},
            watchdog={"action": "running", "timestamp": 1797511500},
            runs=[],
            notices=[],
        )
        data = json.dumps(z).encode()
        r = c.summarize(data)
        self.assertTrue(r["已过期或时钟异常"])
        self.assertNotEqual(r["状态"], "正常")
        self.assertEqual(r["快照SHA256"], hashlib.sha256(data).hexdigest())

    def test_login_requires_user_terminal(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(c, "arch", return_value="amd64"),
            patch.object(c, "checked"),
            patch.object(c, "BASE", Path(d)),
            patch.object(c.sys.stdin, "isatty", return_value=False),
            patch.object(c.subprocess, "run") as call,
        ):
            with self.assertRaisesRegex(RuntimeError, "终端"):
                c.main(["login"])
            call.assert_not_called()


if __name__ == "__main__":
    unittest.main()
