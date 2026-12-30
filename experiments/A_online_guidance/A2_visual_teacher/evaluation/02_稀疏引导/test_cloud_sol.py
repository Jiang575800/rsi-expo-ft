"""离线核对预算、恢复、并发、失败处理及合成图像的请求格式。"""

import base64
import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, Mock, patch

import cloud_sol as sol


PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAIAAAABCAIAAAB7QOjdAAAAD0lEQVR4nGP4z8DA8J8BAAf/Af8Bf4mnAAAAAElFTkSuQmCC"
)
ARGS = (21, 42, 100, "entry", [PNG] * 3)


def reply():
    return {
        "status": "completed", "model": sol.MODEL, "reasoning": {"effort": "low"},
        "usage": {"input_tokens": 100, "output_tokens": 5},
        "output": [{"type": "message", "content": [
            {"type": "output_text", "text": '{"choice":"PUT"}'}
        ]}],
    }


class CloudTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)
        self.send = Mock(return_value=reply())

    def make(self, limit=5):
        return sol.CloudTeacher(self.out, limit, transport=self.send)

    def test_persistent_exact_cache(self):
        t = self.make()
        item = t.ask(*ARGS)
        self.assertEqual((item["choice"], item["cached"]), ("PUT", False))
        item["choice"] = "MAIN"
        t = self.make()
        self.assertTrue(t.ask(*ARGS)["cached"])
        self.assertEqual(t.ask(*ARGS)["choice"], "PUT")
        changed = list(ARGS[-1])
        changed[-1] += b"changed"
        self.assertFalse(t.ask(*ARGS[:-1], changed)["cached"])
        self.assertFalse(t.ask(*ARGS[:3], "review", ARGS[-1])["cached"])
        self.assertFalse(t.ask(21, 142, *ARGS[2:])["cached"])
        self.assertEqual(self.send.call_count, 4)
        stats = self.make().stats()
        self.assertEqual([stats[k] for k in ("外部教师调用", "复用次数", "输入token", "输出token")],
                         [4, 2, 400, 20])
        self.assertNotIn("base64", t.journal.read_text())

    def test_parallel_duplicate(self):
        t = self.make(1)
        with ThreadPoolExecutor(5) as pool:
            replies = list(pool.map(lambda _: t.ask(*ARGS), range(10)))
        self.assertEqual(sum(r["cached"] for r in replies), 9)
        self.send.assert_called_once()
        with self.assertRaises(sol.BudgetExhausted):
            self.make(1).ask(24, *ARGS[1:])

    @patch.object(sol.time, "sleep")
    def test_retry_accounting(self, sleep):
        self.send.side_effect = [sol._HTTPError(429, 7), TimeoutError(), reply()]
        t = self.make(3)
        self.assertEqual(t.ask(*ARGS)["call"], 3)
        self.assertEqual([s.args[0] for s in sleep.call_args_list], [7, 4])
        stats = self.make().stats()
        self.assertEqual((stats["外部教师调用"], stats["失败次数"], stats["未决次数"]), (3, 2, 0))
        self.assertEqual(stats["输入token"], 100)

    @patch.object(sol.time, "sleep")
    def test_retry_never_exceeds_limit(self, sleep):
        self.send.side_effect = TimeoutError()
        with self.assertRaises(sol.BudgetExhausted):
            self.make(2).ask(*ARGS)
        self.assertEqual(self.send.call_count, 2)
        with self.assertRaises(sol.TeacherError):
            self.make(5).ask(*ARGS)
        self.assertEqual(self.make().calls, 5)

    def test_pending_is_counted_after_interruption(self):
        self.send.side_effect = KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            self.make(1).ask(*ARGS)
        recovered = self.make(1)
        self.assertEqual(recovered.stats()["未决次数"], 1)
        with self.assertRaises(sol.BudgetExhausted):
            recovered.ask(*ARGS)
        self.send.assert_called_once()

    def test_permanent_error_no_leak(self):
        self.send.side_effect = [sol._HTTPError(401), ValueError("sensitive"),
                                 dict(reply(), model="other")]
        t = self.make()
        for _ in range(3):
            with self.assertRaises(RuntimeError) as caught:
                t.ask(*ARGS)
            self.assertNotIsInstance(caught.exception, sol.TeacherError)
            self.assertNotIn("sensitive", str(caught.exception))
        self.assertEqual(t.calls, 3)
        self.assertEqual(t.inputs, 100)
        self.assertNotIn("sensitive", t.journal.read_text())

    def test_corrupt_or_concurrent_ledger_stops(self):
        t = self.make()
        other = self.make()
        t.ask(*ARGS)
        with self.assertRaises(RuntimeError):
            other.ask(*ARGS)
        with t.journal.open("ab") as stream:
            stream.write(b'{')
        with self.assertRaises(RuntimeError):
            self.make()
        self.send.assert_called_once()

    @patch.object(sol.http.client, "HTTPSConnection")
    def test_transport_only_mock(self, connect):
        connection = connect.return_value
        result = MagicMock(status=200)
        result.read.return_value = json.dumps(reply()).encode()
        connection.getresponse.return_value.__enter__.return_value = result
        t = sol.CloudTeacher(self.out, 3)
        with patch.object(sol, "os", wraps=sol.os) as fake:
            fake.environ = {"RSI_TEACHER_API_KEY": "dummy-test-only"}
            t.ask(*ARGS)
            self.assertEqual(connect.call_args.args, ("api.openai.com", 443))
            self.assertEqual(connection.request.call_args.args, ("POST", "/v1/responses"))
            body = json.loads(connection.request.call_args.kwargs["body"])
            self.assertEqual(body["model"], "gpt-6.2-sol")
            self.assertEqual(body["reasoning"], {"effort": "low"})
            self.assertEqual(body["service_tier"], "default")
            self.assertFalse(body["store"])
            self.assertEqual(len(body["input"][0]["content"]), 4)
            fake.environ["RSI_SOL_PROXY"] = "http://127.0.0.1:1234"
            t.ask(24, *ARGS[1:])
            self.assertEqual(connect.call_args.args, ("127.0.0.1", 1234))
            connection.set_tunnel.assert_called_once()
            result.status = 302
            result.getheader.return_value = ""
            with self.assertRaises(RuntimeError):
                t.ask(25, *ARGS[1:])
            self.assertEqual(connect.call_count, 3)
        self.assertNotIn("dummy-test-only", t.journal.read_text())


if __name__ == "__main__":
    unittest.main()
