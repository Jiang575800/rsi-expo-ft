"""传输层离线测试。只注入假环境，替换全部网络连接。"""

import json
import ssl
import unittest
from unittest.mock import patch

from sol_transport import ResponsesTransport, TransportError


class TransportTests(unittest.TestCase):
    def setUp(self):
        self.env = {"OPENAI_API_KEY": "mock-key"}
        self.enterContext(patch("sol_transport.os", environ=self.env))
        self.factory = self.enterContext(
            patch("sol_transport.http.client.HTTPSConnection")
        )
        self.conn = self.factory.return_value
        self.response = self.conn.getresponse.return_value.__enter__.return_value
        self.response.status = 200
        self.response.read.return_value = (
            b'{"status":"completed","usage":{"input_tokens":1}}'
        )
        self.send = ResponsesTransport()
        self.body = {
            "model": "gpt-6.2-sol",
            "reasoning": {"effort": "low"},
            "store": False,
            "service_tier": "default",
            "input": "保持主令",
        }

    def test_direct(self):
        self.assertEqual(self.send(self.body)["usage"], {"input_tokens": 1})
        self.assertEqual(self.factory.call_args.args, ("api.openai.com", 443))
        context = self.factory.call_args.kwargs["context"]
        self.assertTrue(context.check_hostname)
        self.assertEqual(context.verify_mode, ssl.CERT_REQUIRED)
        self.conn.set_tunnel.assert_not_called()
        self.conn.request.assert_called_once()
        request = self.conn.request.call_args
        self.assertEqual(request.args, ("POST", "/v1/responses"))
        self.assertEqual(json.loads(request.kwargs["body"]), self.body)
        self.assertEqual(request.kwargs["headers"]["Authorization"], "Bearer mock-key")
        self.conn.close.assert_called_once()

    def test_proxy_and_overrides(self):
        self.env.update(
            RSI_TEACHER_API_KEY="mock-preferred",
            RSI_TEACHER_TRANSPORT="platform_proxy",
            RSI_TEACHER_PROXY="http://127.0.0.1:8080/",
        )
        self.send(self.body)
        self.assertEqual(self.factory.call_args.args, ("127.0.0.1", 8080))
        self.conn.set_tunnel.assert_called_once_with(
            "api.openai.com", 443, headers={"Host": "api.openai.com:443"}
        )
        self.assertEqual(
            self.conn.request.call_args.kwargs["headers"]["Authorization"],
            "Bearer mock-preferred",
        )
        self.env["RSI_SOL_PROXY"] = "http://[::1]:8888"
        self.send(self.body)
        self.assertEqual(self.factory.call_args.args, ("::1", 8888))

    def test_bad_configuration_never_sends(self):
        for change in (
            {"store": True},
            {"service_tier": "fast"},
            {"stream": True},
            {"model": "unknown"},
            {"reasoning": {"effort": "high"}},
        ):
            with self.assertRaises(TransportError):
                self.send({**self.body, **change})
        self.env["RSI_TEACHER_TRANSPORT"] = "platform_proxy"
        for url in (
            "",
            "http://example.org:8080",
            "http://user@127.0.0.1:9999",
            "http://127.0.0.1:80/path",
            "https://127.0.0.1:8000",
            "http://127.0.0.1:bad",
        ):
            self.env["RSI_TEACHER_PROXY"] = url
            with self.assertRaises(TransportError):
                self.send(self.body)
        self.env.clear()
        with self.assertRaises(TransportError):
            self.send(self.body)
        self.factory.assert_not_called()

    def test_no_redirect_retry_or_leak(self):
        for status in (301, 307, 401, 429, 503, 200):
            self.conn.reset_mock()
            self.response.status = status
            self.response.read.return_value = b"mock-key"
            with self.assertRaises(TransportError) as failed:
                self.send(self.body)
            self.assertNotIn("mock-key", str(failed.exception))
            self.assertIsNone(failed.exception.__context__)
            self.conn.request.assert_called_once()
            self.conn.close.assert_called_once()
        self.conn.request.side_effect = OSError("mock-key")
        with self.assertRaises(TransportError) as failed:
            self.send(self.body)
        self.assertNotIn("mock-key", str(failed.exception))
        self.assertIsNone(failed.exception.__context__)


if __name__ == "__main__":
    unittest.main()
