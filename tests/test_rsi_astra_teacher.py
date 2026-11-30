import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

from expo_ft.subtasks.budget import Budget, BudgetError, BudgetExceeded
from expo_ft.subtasks.teacher import (
    ASTRA_62_MODEL,
    ASTRA_MODEL,
    AstraInputCountError,
    Teacher,
)


def stream(data):
    return io.BytesIO(json.dumps(data).encode())


def count(n):
    return stream({"object": "response.input_tokens", "input_tokens": n})


def completed(inputs, outputs, *, model=ASTRA_MODEL, **extra):
    return stream({"model": model, "service_tier": "default", "status": "completed",
                   "usage": {"input_tokens": inputs, "output_tokens": outputs},
                   "output": [{"type": "message", "content": [{"type": "output_text", "text": '{"events":[]}'}]}],
                   **extra})


class AstraTeacherTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {}, clear=True)
        env.start()
        self.addCleanup(env.stop)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.teacher = Teacher(directory.name, model=ASTRA_MODEL, api_key="test-fixture")
        self.teacher.budget = self.budget = Budget.initialize(Path(directory.name) / "budget.jsonl")
        self.content = [{"type": "input_text", "text": "完成了哪些子任务？"},
                        {"type": "input_image", "image_url": "data:image/png;base64,AA=="}]
        self.schema = {"type": "object", "properties": {"events": {"type": "array", "items": {"type": "string"}}},
                       "required": ["events"], "additionalProperties": False}

    def send(self, operation="annotate"):
        return self.teacher._responses(operation, self.content, self.schema)

    def test_v3_responses_count_and_charge_astra_62(self):
        teacher = Teacher(self.teacher.root.parent, model=ASTRA_62_MODEL, api_key="test-fixture",
                          v3_horizon=10)
        teacher.budget = self.budget
        for operation in ("menu", "annotate"):
            with patch.object(teacher._opener, "open", side_effect=[
                count(396), completed(396, 90, model=ASTRA_62_MODEL),
            ]) as requests:
                self.assertEqual(teacher.request_api(operation, self.content, self.schema), {"events": []})
            endpoints = [entry.args[0].full_url for entry in requests.call_args_list]
            self.assertEqual(endpoints, ["https://api.openai.com/v1/responses/input_tokens",
                                         "https://api.openai.com/v1/responses"])
            self.assertTrue(all(json.loads(entry.args[0].data)["model"] == ASTRA_62_MODEL
                                for entry in requests.call_args_list))
        self.assertEqual(self.budget.status()["spent_microusd"], 2 * (396 * 8 + 90 * 40))

    def test_exact_multimodal_count_precedes_reserved_generation(self):
        def serve(req, timeout):
            body = json.loads(req.data)
            if req.full_url.endswith("/responses/input_tokens"):
                self.assertEqual(self.budget.status()["reserved_microusd"], 0)
                self.assertEqual(set(body), {"model", "input", "text", "reasoning"})
                self.counted = body
                return count(900)
            self.assertEqual(req.full_url, "https://api.openai.com/v1/responses")
            self.assertEqual({k: body[k] for k in self.counted}, self.counted)
            self.assertEqual(body["input"][0]["content"], self.content)
            self.assertEqual(body["text"]["format"]["schema"], self.schema)
            self.assertEqual(body["reasoning"], {"effort": "low"})
            self.assertEqual(body["prompt_cache_options"], {"mode": "explicit"})
            self.assertEqual(body["service_tier"], "default")
            self.assertIs(body["store"], False)
            self.assertNotIn("tools", body)
            self.assertEqual(body["max_output_tokens"], 1536)
            self.assertEqual(self.budget.status()["reserved_microusd"], (900 + 64) * 10 + 1536 * 50)
            return completed(900, 35)
        with patch.object(self.teacher._opener, "open", side_effect=serve) as requests:
            self.assertEqual(self.send(), {"events": []})
        self.assertEqual(requests.call_count, 2)
        self.assertEqual(self.budget.status()["spent_microusd"], 900 * 10 + 35 * 50)
        self.assertEqual(self.budget.status()["reserved_microusd"], 0)
        usage_path, = (self.teacher.root / "usage").glob("*.json")
        self.assertEqual(json.loads(usage_path.read_text()), {
            "model": ASTRA_MODEL, "operation": "annotate", "reservation": usage_path.stem,
            "input_tokens": 900, "output_tokens": 35, "service_tier": "default", "status": "completed",
        })

    def test_malformed_or_failed_counts_do_not_generate_or_reserve(self):
        for invalid in ({"object": "response", "input_tokens": 22},
                        {"object": "response.input_tokens", "input_tokens": True},
                        {"object": "response.input_tokens", "input_tokens": 1_050_000}):
            with self.subTest(invalid=invalid), patch.object(self.teacher._opener, "open",
                                                             return_value=stream(invalid)) as send:
                with self.assertRaises(AstraInputCountError):
                    self.send()
                self.assertEqual(send.call_count, 1)
        with patch("expo_ft.subtasks.teacher.time.sleep") as wait, patch.object(
                self.teacher._opener, "open", side_effect=TimeoutError("private-string")) as send:
            with self.assertRaises(AstraInputCountError) as caught:
                self.send()
            self.assertNotIn("private-string", str(caught.exception))
            self.assertEqual(send.call_count, 3)
            self.assertEqual(wait.call_count, 2)
        self.assertEqual(self.budget.status()["reserved_microusd"], 0)
        self.assertEqual(self.budget.status()["spent_microusd"], 0)

    def test_free_count_retries_only_transient_http_errors(self):
        def http(status):
            return HTTPError("https://fixture.invalid", status, "private-string", None, io.BytesIO())
        for code in (400, 401, 403, 404):
            with self.subTest(code=code), patch.object(self.teacher._opener, "open", side_effect=http(code)) as send:
                with self.assertRaisesRegex(AstraInputCountError, f"HTTP {code}"):
                    self.send()
                self.assertEqual(send.call_count, 1)
                self.assertEqual(self.budget.status()["reserved_microusd"], 0)
        with patch("expo_ft.subtasks.teacher.time.sleep"), patch.object(self.teacher._opener, "open", side_effect=[
                http(429), http(503), count(70), completed(70, 21)]) as send:
            self.assertEqual(self.send(), {"events": []})
            self.assertEqual([c.args[0].full_url.split("/")[-1] for c in send.call_args_list],
                             ["input_tokens", "input_tokens", "input_tokens", "responses"])

    def test_cost_cap_is_checked_after_free_count_before_generation(self):
        self.budget.reserve(9_999_900, operation="menu")
        with patch.object(self.teacher._opener, "open", return_value=count(10)) as send:
            with self.assertRaises(BudgetExceeded):
                self.send("menu")
        self.assertEqual(send.call_count, 1)
        self.assertTrue(send.call_args.args[0].full_url.endswith("/responses/input_tokens"))
        self.assertEqual(self.budget.status()["reserved_microusd"], 9_999_900)

    def test_long_context_rates_and_unknown_generation_receipt(self):
        with patch.object(self.teacher._opener, "open",
                          side_effect=[count(272_001), completed(272_001, 30)]) as send:
            self.send("menu")
        self.assertEqual(json.loads(send.call_args.args[0].data)["max_output_tokens"], 1024)
        self.assertEqual(self.budget.status()["spent_microusd"], 272_001 * 20 + 30 * 75)
        with patch.object(self.teacher._opener, "open",
                          side_effect=[count(40), completed(40, 30, model="gpt-6.2-astra")]):
            with self.assertRaises(BudgetError):
                self.send("menu")
        self.assertEqual(self.budget.status()["reserved_microusd"], (40 + 64) * 10 + 1024 * 50)

    def test_cache_breakpoints_are_rejected_before_any_request(self):
        self.content[0]["prompt_cache_breakpoint"] = {"mode": "explicit"}
        with patch.object(self.teacher._opener, "open") as send, self.assertRaises(ValueError):
            self.send()
        send.assert_not_called()

    def test_accounted_incomplete_output_and_unaccounted_missing_usage(self):
        with patch.object(self.teacher._opener, "open",
                          side_effect=[count(60), completed(60, 384, status="incomplete")]):
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                self.send("menu")
        self.assertEqual(self.budget.status()["spent_microusd"], 60 * 10 + 384 * 50)
        self.assertEqual(self.budget.status()["reserved_microusd"], 0)
        with patch.object(self.teacher._opener, "open",
                          side_effect=[count(100), completed(100, 30, usage=None)]):
            with self.assertRaises(BudgetError):
                self.send("menu")
        self.assertEqual(self.budget.status()["reserved_microusd"], (100 + 64) * 10 + 1024 * 50)
        audit = [json.loads(p.read_text()) for p in (self.teacher.root / "usage").glob("*.json")]
        self.assertEqual({r["status"] for r in audit}, {"completed", "incomplete"})
        self.assertIn(None, {r["input_tokens"] for r in audit})

    def test_audit_filesystem_failure_still_charges_real_usage(self):
        with self.assertLogs("expo_ft.subtasks.teacher", level="WARNING"), patch.object(
                self.teacher, "_record_astra_usage", side_effect=OSError), patch.object(
                self.teacher._opener, "open", side_effect=[count(80), completed(80, 19)]):
            self.assertEqual(self.send(), {"events": []})
        self.assertEqual(self.budget.status()["spent_microusd"], 80 * 10 + 19 * 50)
        self.assertEqual(self.budget.status()["reserved_microusd"], 0)
