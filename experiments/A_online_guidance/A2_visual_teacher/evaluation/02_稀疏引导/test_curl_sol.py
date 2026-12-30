"""仅模拟子进程，无网络请求。"""

import json
import ssl
import subprocess
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import curl_sol as curl
from cloud_sol import _HTTPError, make_request
from test_cloud_sol import ARGS, reply


class CurlTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)
        for name, target, attr in (("system", curl, "os"), ("run", subprocess, "run")):
            mock = patch.object(target, attr)
            setattr(self, name, mock.start())
            self.addCleanup(mock.stop)
        self.system.environ = {"RSI_TEACHER_API_KEY": "fake-only-test",
                               "CURL_CA_BUNDLE": "ignored", "SSLKEYLOGFILE": "ignored"}
        self.payload = make_request("entry", ARGS[-1])
        self.run.return_value = Mock(returncode=0, stdout=json.dumps(reply()).encode() + b"\n200 0 ")

    def test_config_only_and_verified_origin(self):
        teacher = curl.local_teacher(self.out, 2)
        self.assertEqual(teacher.ask(*ARGS)["choice"], "PUT")
        cmd, kw = self.run.call_args.args[0], self.run.call_args.kwargs
        self.assertEqual(cmd[:2], ["/usr/bin/curl", "--disable"])
        self.assertEqual(cmd[-2:], ["--url", "https://api.openai.com/v1/responses"])
        self.assertIn("--no-insecure", cmd)
        self.assertIn("--no-location", cmd)
        self.assertEqual(cmd[cmd.index("--config") + 1], "-")
        self.assertEqual(kw["env"], {})
        self.assertEqual(kw["stderr"], subprocess.DEVNULL)
        self.assertNotIn("fake-only-test", str(cmd) + teacher.journal.read_text())
        header, data = kw["input"].decode().splitlines()
        self.assertEqual(header, 'header = "Authorization: Bearer fake-only-test"')
        self.assertEqual(json.loads(json.loads(data.removeprefix("data-binary = "))), self.payload)

    def test_no_config_injection_or_model_override(self):
        for field, value in (("model", "other"), ("reasoning", {"effort": "high"}),
                             ("store", True), ("service_tier", "flex"), ("stream", True),
                             ("max_output_tokens", 1024)):
            with self.assertRaises(ValueError):
                curl._send({**self.payload, field: value})
        self.system.environ["RSI_TEACHER_API_KEY"] = 'demo"\ninsecure'
        with self.assertRaises(_HTTPError):
            curl._send(self.payload)
        self.run.assert_not_called()

    def test_error_classification_without_forwarding_response(self):
        for code, output, kind in ((60, b"", ssl.SSLError), (28, b"", ConnectionError),
                                   (0, b"private\n200 7 ", ssl.SSLError),
                                   (0, b"private\n302 0 ", _HTTPError),
                                   (0, b"private\n429 0 10", _HTTPError),
                                   (0, b"private\n200 0 ", RuntimeError)):
            self.run.return_value = Mock(returncode=code, stdout=output)
            with self.assertRaises(kind) as err:
                curl._send(self.payload)
            self.assertNotIn("private", str(err.exception))
            if b"429" in output:
                self.assertEqual(err.exception.delay, 10)
        self.run.side_effect = subprocess.TimeoutExpired("dummy", 50)
        with self.assertRaises(TimeoutError):
            curl._send(self.payload)

    def test_thread_isolation(self):
        teacher = curl.local_teacher(self.out, 4)
        with ThreadPoolExecutor(4) as pool:
            rows = list(pool.map(lambda i: teacher.ask(i, *ARGS[1:]), range(4)))
        self.assertEqual(sorted(r["call"] for r in rows), [1, 2, 3, 4])
        self.assertEqual(self.run.call_count, 4)
        self.assertTrue(curl.local_teacher(self.out, 4).ask(2, *ARGS[1:])["cached"])


if __name__ == "__main__":
    unittest.main()
