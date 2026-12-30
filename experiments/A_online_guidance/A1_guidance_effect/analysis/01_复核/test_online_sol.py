"""只使用模拟传输、临时目录和合成图像的视觉引导测试。"""

import base64
import json
import os
import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import online_sol as sol

try:
    from PIL import Image
except ImportError:
    Image = None


# 各含左右两个像素的三张无损 PNG，按时间改变蓝色通道。
FRAMES = [
    base64.b64decode(s)
    for s in (
        "iVBORw0KGgoAAAANSUhEUgAAAAIAAAABCAIAAAB7QOjdAAAAD0lEQVR4nGP4z8DA8J8BAAf/Af8Bf4mnAAAAAElFTkSuQmCC",
        "iVBORw0KGgoAAAANSUhEUgAAAAIAAAABCAIAAAB7QOjdAAAAD0lEQVR4nGP4z8DI8J8RAAgEAgEpqymbAAAAAElFTkSuQmCC",
        "iVBORw0KGgoAAAANSUhEUgAAAAIAAAABCAIAAAB7QOjdAAAAD0lEQVR4nGP8z8DE+J8BAAgRAgPoSfhpAAAAAElFTkSuQmCC",
    )
]


def reply(choice="PUT"):
    part = {"type": "output_text", "text": json.dumps({"choice": choice})}
    return {
        "model": "gpt-6.2-sol-2026-12-01",
        "reasoning": {"effort": "low"},
        "service_tier": "default",
        "status": "completed",
        "output": [{"type": "message", "content": [part]}],
        "usage": {"input_tokens": 1024, "output_tokens": 14},
    }


class OnlineSolTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.env = {}
        self.enterContext(
            patch.object(
                sol, "os", SimpleNamespace(getenv=self.env.get, fsync=os.fsync)
            )
        )
        self.enterContext(
            patch.object(
                sol, "ResponsesTransport", side_effect=AssertionError("禁止联网")
            )
        )
        self.send = Mock(return_value=reply())
        self.args = (36, 42, 100, "entry", FRAMES)

    def teacher(self):
        return sol.SolTeacher("smoke", self.root, transport=self.send)

    def journal(self):
        raw = (self.root / "Sol请求.jsonl").read_text(encoding="utf-8")
        self.assertNotIn("base64", raw)
        return [json.loads(line)["status"] for line in raw.splitlines()]

    def test_contract_and_order(self):
        p = sol.make_request("entry", FRAMES)
        self.assertEqual(p["model"], "gpt-6.2-sol")
        self.assertEqual(p["reasoning"], {"effort": "low"})
        self.assertEqual(p["service_tier"], "default")
        self.assertIs(p["store"], False)
        self.assertEqual(p["max_output_tokens"], 512)
        fmt = p["text"]["format"]
        self.assertEqual((fmt["type"], fmt["strict"]), ("json_schema", True))
        self.assertEqual(fmt["schema"]["properties"]["choice"]["enum"], ["MAIN", "PUT"])
        self.assertEqual(fmt["schema"]["required"], ["choice"])
        self.assertIs(fmt["schema"]["additionalProperties"], False)
        (msg,) = p["input"]
        self.assertEqual(msg["role"], "user")
        text, *images = msg["content"]
        self.assertEqual(text["type"], "input_text")
        self.assertNotEqual(
            text, sol.make_request("review", FRAMES)["input"][0]["content"][0]
        )
        self.assertEqual(len(images), 3)
        for item, frame in zip(images, FRAMES):
            self.assertEqual(item["type"], "input_image")
            prefix, data = item["image_url"].split(",")
            self.assertEqual(prefix, "data:image/png;base64")
            self.assertEqual(base64.b64decode(data, validate=True), frame)

    @unittest.skipIf(Image is None, "像素核对需安装 Pillow")
    def test_camera_order(self):
        class Pixel(bytes):
            __array_interface__ = {"shape": (1, 1, 3), "typestr": "|u1"}  # noqa: RUF012

        obs = {"image": Pixel([255, 0, 0]), "wrist_image": Pixel([0, 255, 0])}
        with Image.open(BytesIO(sol.frame_pair(obs))) as panel:
            self.assertEqual(panel.size, (2, 1))
            self.assertEqual(panel.tobytes(), obs["image"] + obs["wrist_image"])

    def test_bad_input_never_calls(self):
        teacher = self.teacher()
        wrong_layout = FRAMES[0][:16] + (1).to_bytes(4, "big") + FRAMES[0][20:]
        for frames in (FRAMES[:2], [wrong_layout] * 3, [b"not-image"] * 3):
            with self.assertRaises(ValueError):
                teacher.ask(*self.args[:-1], frames)
        self.send.assert_not_called()
        self.assertEqual(teacher.calls, 0)

    def test_cache_and_budget(self):
        self.env["GUIDE_MAX_CALLS"] = "1"
        teacher = self.teacher()
        first = teacher.ask(*self.args)
        first["choice"] = "MAIN"
        second = teacher.ask(*self.args)
        self.assertTrue(second["cached"])
        self.assertEqual(second["choice"], "PUT")
        with self.assertRaises(ValueError):
            teacher.ask(*self.args[:-1], FRAMES[::-1])
        with self.assertRaises(RuntimeError):
            teacher.ask(36, 42, 100, "review", FRAMES)
        self.send.assert_called_once()
        stats = teacher.stats()
        self.assertEqual((stats["外部教师调用"], stats["复用次数"]), (1, 1))
        self.assertEqual((stats["输入token"], stats["输出token"]), (1024, 14))
        self.assertEqual(self.journal(), ["pending", "completed"])
        with self.assertRaises(ValueError):
            self.teacher()

    def test_stage_limit_and_seed_isolation(self):
        self.env["GUIDE_MAX_CALLS"] = "0"
        with self.assertRaises(ValueError):
            self.teacher()
        self.env["GUIDE_MAX_CALLS"] = "9999"
        teacher = self.teacher()
        self.assertEqual(teacher.limit, sol.LIMITS["smoke"])
        for seed in (42, 142):
            teacher.ask(36, seed, 100, "entry", FRAMES)
        self.assertEqual(self.send.call_count, 2)

    def test_protocol_rejects_wrong_answers(self):
        self.assertEqual(sol.decode(reply("MAIN")), "MAIN")
        for body in (
            reply("CLOSE"),
            dict(reply(), model="other"),
            dict(reply(), output=[]),
            dict(reply(), status="incomplete"),
            dict(reply(), service_tier="fast"),
            dict(reply(), reasoning={"effort": "high"}),
        ):
            with self.assertRaises(ValueError):
                sol.decode(body)

    def test_failure_stops_without_retry_or_fallback(self):
        for bad in (
            OSError("private-error"),
            reply("UNKNOWN"),
            dict(reply(), usage={"input_tokens": True, "output_tokens": 11}),
        ):
            with (
                self.subTest(error=type(bad).__name__),
                TemporaryDirectory() as directory,
            ):
                self.root = Path(directory)
                self.send = Mock(side_effect=[bad])
                teacher = self.teacher()
                with self.assertRaises(RuntimeError) as failure:
                    teacher.ask(*self.args)
                self.assertNotIn("private-error", str(failure.exception))
                with self.assertRaises(RuntimeError):
                    teacher.ask(*self.args)
                self.send.assert_called_once()
                self.assertEqual(teacher.calls, 1)
                self.assertFalse(teacher.cache)
                self.assertEqual(self.journal(), ["pending", "failed"])
                with self.assertRaises(ValueError):
                    self.teacher()


if __name__ == "__main__":
    unittest.main()
