import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread

import numpy as np

from expo_ft.subtasks import EpisodeArchive, Teacher
from expo_ft.subtasks.budget import Budget, BudgetError
from expo_ft.subtasks.teacher import BUDGET_MODEL


class SubtaskTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.calls = []
        self.events = []
        self.choice = "CUP"
        self.fail_annotation = False

        def request(operation, content, schema):
            self.calls.append((operation, content))
            if operation == "menu":
                return {"subtasks": [{"subtask_id": "CUP", "instruction": "place the cup"}]}
            if operation == "decision":
                return {"subtask_id": self.choice}
            if self.fail_annotation:
                raise TimeoutError
            return {"events": self.events}

        self.teacher = Teacher(self.tmp.name, request=request)
        self.goal = "place the cup and pudding"
        self.menu = self.teacher.build_menu(self.goal)
        self.store = EpisodeArchive(self.tmp.name, self.goal, self.menu, horizon=10, frame_stride=5)
        self.rng = np.random.default_rng(42)

    @staticmethod
    def obs(t):
        return dict(image=np.full((2, 3, 3), t, np.uint8),
                    wrist_image=np.full((2, 3, 3), 100+t, np.uint8),
                    state=np.full(8, t, np.float32))

    def write_episode(self, identity, length):
        ep = self.store.begin(identity, self.obs(0))
        for t in range(length):
            ep.append(np.full(7, t / 100, np.float32), self.obs(t+1), 0, t+1 == length, 1,
                      "MAIN", t//5)
        return ep

    @staticmethod
    def event(start, evidence):
        return dict(subtask_id="CUP", start_frame=start, evidence_frame=evidence)

    def test_text_menu_cached_and_failed_decision_returns_main(self):
        self.assertEqual(self.menu, {"MAIN": self.goal, "CUP": "place the cup"})
        self.assertEqual(self.teacher.build_menu(self.goal), self.menu)
        self.assertEqual([part["type"] for part in self.calls[0][1]], ["input_text"])
        self.choice = "unknown"
        for _ in range(2):
            self.assertEqual(self.teacher.decision(self.obs(25), self.goal, "MAIN", self.menu,
                                                  episode_id=1, step=25), "MAIN")
        self.assertEqual([kind for kind, _ in self.calls], ["menu", "decision"])

    def test_shared_frozen_menu_across_arms_and_single_current_visual_input(self):
        other = Teacher(Path(self.tmp.name) / "other_arm", menu_dir=self.teacher.menu_dir,
                        request=self.teacher.request)
        self.assertEqual(other.build_menu(self.goal), self.menu)
        self.assertEqual(other.decision(self.obs(25), self.goal, "MAIN", self.menu,
                                        episode_id=6, step=25), "CUP")
        self.assertEqual([kind for kind, _ in self.calls], ["menu", "decision"])
        self.assertEqual([p["type"] for p in self.calls[-1][1]], ["input_text", "input_image"])
        self.assertIn('"step": 25', self.calls[-1][1][0]["text"])

    def test_credentials_are_scoped_to_the_requested_service(self):
        budget = Budget.initialize(Path(self.tmp.name) / "cost.jsonl")
        response = {"model": BUDGET_MODEL, "service_tier": "default", "usage": {"input_tokens": 4, "output_tokens": 2},
                    "status": "completed", "output": [{"type": "message", "content": [
            {"type": "output_text", "text": '{"events":[]}'}]}]}
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-official-key"}, clear=True):
            official = Teacher(self.tmp.name, model=BUDGET_MODEL)
            with patch.object(official._opener, "open") as unopened:
                with self.assertRaises(BudgetError):
                    official._responses("annotate", [], {})
                unopened.assert_not_called()
            official.budget = budget
            with patch.object(official._opener, "open", return_value=io.BytesIO(json.dumps(response).encode())) as send:
                self.assertEqual(official._responses("annotate", [], {}), {"events":[]})
                self.assertEqual(send.call_args.args[0].get_header("Authorization"), "Bearer test-official-key")
                self.assertEqual(budget.status()["spent_microusd"], 27)
                self.assertEqual(json.loads(send.call_args.args[0].data)["max_output_tokens"], 768)
            for endpoint in ("https://teacher.example/v1/responses", "https://api.openai.com:444/v1/responses",
                             "https://api.openai.com/other", "http://127.0.0.1/v1/responses"):
                other = Teacher(self.tmp.name, endpoint=endpoint, model="test")
                with patch.object(other._opener, "open") as send:
                    with self.assertRaisesRegex(RuntimeError, "RSI_TEACHER_API_KEY"):
                        other._responses("annotate", [], {})
                    send.assert_not_called()
            for endpoint in ("http://teacher.example/path", "ftp://localhost/path",
                             "https://wrong@api.openai.com/v1/responses"):
                with self.assertRaises(ValueError):
                    Teacher(self.tmp.name, endpoint=endpoint)

    def test_decisions_with_custom_responses_endpoint_uses_openai_credentials(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "official-test-key"}, clear=True):
            teacher = Teacher(self.tmp.name, endpoint="https://custom.example/v1/responses",
                              api_key="custom-test-key")
            teacher.budget = Budget.initialize(Path(self.tmp.name) / "cost.jsonl")
            answer = {"model": "gpt-6-luna", "usage": {"input_tokens": 40, "output_tokens": 0},
                      "answers": [{"type": "choice", "name": "subtask_id", "choice": "CUP"}]}
            with patch.object(teacher, "_post_json", return_value=answer) as send:
                chosen = teacher.decision(self.obs(25), self.goal, "MAIN", self.menu, episode_id=1, step=25)
            self.assertEqual(chosen, "CUP")
            self.assertEqual(send.call_args.args[:2], ("https://api.openai.com/v1/decisions", "official-test-key"))

    def test_no_authorized_request_follows_a_redirect(self):
        seen = []
        class Redirect(BaseHTTPRequestHandler):
            def do_POST(self):
                seen.append((self.path, self.headers.get("Authorization")))
                self.rfile.read(int(self.headers.get("Content-Length", 0)))
                self.send_response(302)
                self.send_header("Location", "/elsewhere")
                self.end_headers()

            def do_GET(self):
                seen.append((self.path, self.headers.get("Authorization")))
                self.send_response(200)
                self.end_headers()

            def log_message(self, *args):
                pass

        with HTTPServer(("127.0.0.1", 0), Redirect) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with patch.dict(os.environ, {"OPENAI_API_KEY": "unrelated-test-key",
                                             "RSI_TEACHER_API_KEY": "dedicated-test-key"}, clear=True):
                    teacher = Teacher(self.tmp.name, model="test",
                                      endpoint=f"http://127.0.0.1:{server.server_port}/start")
                    teacher.budget = Budget.initialize(Path(self.tmp.name) / "redirect.jsonl")
                    tariff = Path(self.tmp.name) / "test-prices.json"
                    tariff.write_text(json.dumps(dict(endpoint=teacher.endpoint, model="test", context_tokens=1000,
                                                      input_microusd_per_million=100, output_microusd_per_million=100)))
                    os.environ["RSI_TEACHER_TARIFF_FILE"] = str(tariff)
                    with self.assertRaises(HTTPError) as fail:
                        teacher._responses("annotate", [], {})
                    self.assertEqual(fail.exception.code, 302)
                    fail.exception.close()
            finally:
                server.shutdown()
                thread.join()
        self.assertEqual(seen, [("/start", "Bearer dedicated-test-key")])

    def test_events_map_to_actions_ending_before_evidence_and_reuse_receipts(self):
        self.write_episode("round1", 55).seal()
        self.events = [self.event(8, 11), self.event(8, 11), self.event(10, 11)]
        report = self.store.publish(self.teacher, ["round1"])
        self.assertEqual((report["events"], report["windows"], report["pending"]), (2, 6, []))
        self.assertEqual(report["short_events"], 1)
        samples = self.store.sample(128, self.rng)
        self.assertEqual({int(s["state"][0]) for s in samples}, set(range(40, 46)))
        for row in samples:
            start = int(row["state"][0])
            self.assertEqual(row["image"][0, 0, 0], start)
            self.assertEqual(row["wrist_image"][0, 0, 0], 100+start)
            self.assertEqual(row["prompt"], self.menu["CUP"])
            np.testing.assert_allclose(row["actions"][:, 0], np.arange(start,start+10)/100.)
        resumed = EpisodeArchive(self.tmp.name, self.goal, self.menu, horizon=10, frame_stride=5)
        resumed.restore(report["version"])
        self.assertEqual(resumed.window_count, 6)
        self.assertEqual(resumed.publish(self.teacher, ["round1"])["version"], report["version"])
        self.assertEqual([kind for kind,_ in self.calls].count("annotate"), 1)

    def test_malformed_and_failed_requests_retry_empty_event_is_final(self):
        self.write_episode(0, 6).seal()
        self.fail_annotation = True
        result = self.store.publish(self.teacher, [0])
        self.assertEqual(len(result["pending"]), 1)
        self.assertEqual(self.store.sample(1, self.rng), [])
        self.fail_annotation = False
        self.events = [self.event(0, 5)]  # frame IDs for a 6-step episode are 0, 1 and 2
        self.assertEqual(len(self.store.publish(self.teacher, [0])["pending"]), 1)
        self.events = []
        result = self.store.publish(self.teacher, [0])
        self.assertEqual(result["pending"], [])
        self.assertEqual(result["windows"], 0)
        self.store.publish(self.teacher, [0])
        self.assertEqual([kind for kind,_ in self.calls].count("annotate"), 3)

    def test_short_final_frame_partial_and_restart(self):
        writer = self.store.begin("cut", self.obs(0))
        writer.append(np.zeros(7), self.obs(1), 0, False, 1, "MAIN", 0)
        with self.assertRaises(ValueError):
            writer.seal()
        writer.save_partial()
        self.write_episode("real", 6).seal()
        self.events = [self.event(0, 2)]
        report = self.store.publish(self.teacher, ["real"])
        self.assertEqual((report["short_events"], report["windows"]), (1, 0))
        self.write_episode("real", 6).seal()  # same immutable recording
        with self.assertRaises(ValueError):
            self.write_episode("real", 7).seal()
        self.store.restore(None)
        self.assertEqual(self.store.window_count, 0)

if __name__ == "__main__":
    unittest.main()
