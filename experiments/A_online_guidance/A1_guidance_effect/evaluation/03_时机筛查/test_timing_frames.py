"""只用本地假环境检查旁路截图的时间、返回值和失败隔离。"""

from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import sparse as s
from test_sparse import Base, Env
from timing_frames import collect


def png(obs):
    return f"模拟双视角-{obs}".encode()


class CaptureTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name) / "原始局"

    def test_identical_episode_and_steps(self):
        a = s.rollout(Base, None, Env, 36, 142, "A")
        with patch.object(s, "_frame", side_effect=png) as frame, \
             patch.object(Base, "sample", wraps=Base.sample) as sample:
            b = s.rollout(Base, None, collect(Env, self.out), 36, 142, "A")
        a.pop("seconds")
        b.pop("seconds")
        self.assertEqual(a, b)
        self.assertEqual(sample.call_count, len(a["blocks"]))
        times = [80, 90, 95, 100, 105, 110, 115, 120, 130]
        self.assertEqual([call.args[0] for call in frame.call_args_list], times)
        self.assertEqual({p.name: p.read_bytes() for p in self.out.iterdir()},
                         {f"{t}.png": png(t) for t in times})

    def test_early_stop_includes_terminal_image(self):
        for end, expected in ((79, set()), (90, {"80.png", "90.png"})):
            folder = self.out / str(end)
            factory = collect(lambda: Env(natural=end), folder)
            with patch.object(s, "_frame", side_effect=png):
                a = s.rollout(Base, None, factory, 36, 142, "A")
            self.assertEqual(a["step"], end)
            self.assertEqual({p.name for p in folder.glob("*.png")}, expected)

    def test_dual_camera_png(self):
        try:
            import numpy as np
            from PIL import Image
        except ImportError:
            self.skipTest("本机未安装 NumPy 或 Pillow")
        env = Mock()
        image = np.full((256, 256, 3), 27, dtype=np.uint8)
        obs = dict(image=image, wrist_image=image + 100)
        env.step.return_value = (obs, 0, False, False)
        wrapped = collect(lambda: env, self.out)()
        wrapped.reset()
        for _ in range(80):
            wrapped.step(None)
        path = self.out / "80.png"
        self.assertEqual(path.read_bytes(), s._frame(obs))
        with Image.open(path) as frame:
            self.assertEqual((frame.format, frame.mode, frame.size), ("PNG", "RGB", (512, 256)))
            self.assertEqual(frame.getpixel((255, 0)), (27, 27, 27))
            self.assertEqual(frame.getpixel((256, 0)), (127, 127, 127))

    def test_return_identity_and_reset(self):
        original = Mock()
        original.step.return_value = (object(), 1, False, False)
        factory = Mock(return_value=original)
        wrapped = collect(factory, self.out)(split="test")
        factory.assert_called_once_with(split="test")
        self.assertIs(wrapped._sim, original._sim)
        self.assertIs(wrapped.close, original.close)
        with patch.object(s, "_frame", return_value=b"img") as frame:
            for _ in range(2):
                self.assertIs(wrapped.reset(init_id=36), original.reset.return_value)
                for i in range(80):
                    self.assertIs(wrapped.step(i), original.step.return_value)
            self.assertEqual(frame.call_count, 2)
        with self.assertRaises(RuntimeError):
            original.step.side_effect = RuntimeError("环境自身出错")
            wrapped.step(0)

    def test_capture_failures_only(self):
        errors = StringIO()
        with patch.object(s, "_frame", side_effect=[ValueError()] + [b"png"]*8), \
             patch.object(s, "_atomic", side_effect=OSError()) as save, redirect_stderr(errors):
            run = s.rollout(Base, None, collect(Env, self.out), 36, 142, "A")
        self.assertTrue(run["success"])
        self.assertEqual(run["step"], 240)
        self.assertEqual(save.call_count, 8)
        self.assertIn("ValueError", errors.getvalue())
        self.assertIn("OSError", errors.getvalue())


if __name__ == "__main__":
    unittest.main()
