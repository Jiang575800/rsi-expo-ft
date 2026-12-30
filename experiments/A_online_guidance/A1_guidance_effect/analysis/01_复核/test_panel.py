"""仅用内存中的合成图、批注和教师测试固定候选选令。"""

import json
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import panel

try:
    from PIL import Image, PngImagePlugin
except ImportError:
    Image = None


def judgments():
    labels = {}
    for init in range(21, 35):
        labels[f"{init}-42-100"] = {
            "通过": True,
            "原因": "停滞了" if init < 31 else "可以接",
        }
    for init in (21, 22, 23, 24, 35, 36, 37, 38, 39):
        labels[f"{init}-42-120"] = {"通过": False, "原因": "继续主任务"}
    labels["38-42-125"] = {"通过": False, "原因": "本候选未被选作干预切点。"}
    return labels


def image_bytes(height=40):
    image = Image.new("RGB", (16, height))
    for j in range(5):
        for side in range(2):
            image.paste((j, side, 100), (side * 8, j * 8, side * 8 + 8, j * 8 + 8))
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("label", "hidden-manual-judgment")
    stream = BytesIO()
    image.save(stream, format="PNG", pnginfo=metadata)
    return stream.getvalue()


class FakeTeacher:
    def __init__(self, answer="PUT"):
        self.answer = answer
        self.calls = []

    def ask(self, init_id, seed, step, mode, frames):
        self.calls.append((init_id, seed, step, mode, frames))
        return {
            "choice": self.answer,
            "request_hash": str(len(self.calls)),
            "mode": mode,
        }


def simulate(teacher, *, reverse=False, damaged=False):
    labels = judgments()
    if reverse:
        labels = dict(reversed(list(labels.items())))
    folders = Path("合成输入")
    files = {folders / "人工核验.json": json.dumps({"judgments": labels}).encode()}
    data = image_bytes()
    for name in labels:
        files[folders / "待核验候选" / (name + ".png")] = data
    if damaged:
        files[folders / "待核验候选/26-42-100.png"] = image_bytes(41)
    with patch.object(Path, "read_bytes", lambda p: files[p]):
        return panel.evaluate_panel(folders, teacher)


class LabelsTest(unittest.TestCase):
    def test_ambiguous_not_negative(self):
        labels = judgments()
        labels["38-42-120"]["原因"] = "不确定"
        with self.assertRaisesRegex(ValueError, "含糊标注"):
            panel._labels(labels)


@unittest.skipUnless(Image, "合成图测试需要 Pillow")
class PanelTest(unittest.TestCase):
    def test_input_order_and_pixels(self):
        teacher = FakeTeacher()
        result = simulate(teacher)
        self.assertEqual(len(teacher.calls), 24)
        self.assertEqual(result, simulate(FakeTeacher(), reverse=True))
        self.assertNotEqual([r["候选"] for r in result["逐项"]], sorted(judgments()))
        for row, (init, seed, step, mode, frames) in zip(result["逐项"], teacher.calls):
            self.assertEqual((row["候选"], mode), (f"{init}-42-{step:03d}", "entry"))
            self.assertEqual(len(frames), 3)
            for i, raw in zip((0, 2, 4), frames):
                with Image.open(BytesIO(raw)) as image:
                    self.assertEqual((image.format, image.size), ("PNG", (16, 8)))
                    self.assertNotIn("label", image.info)
                    for side in range(2):
                        self.assertEqual(image.getpixel((side * 8, 0)), (i, side, 100))
        json.dumps(result, allow_nan=False)

    def test_denominators(self):
        put = simulate(FakeTeacher())["汇总"]
        self.assertEqual((put["不同初态数"], put["主评分候选数"]), (19, 23))
        self.assertEqual((put["允许干预"]["PUT"], put["明确停滞"]["PUT"]), (14, 10))
        self.assertEqual((put["误报数"], put["未选中"]["PUT"]), (9, 1))
        main = simulate(FakeTeacher("MAIN"))["汇总"]
        self.assertEqual(
            (main["与人工一致数"], main["漏报数"], main["明确保持误报率"]), (9, 14, 0)
        )

    def test_bad_input_stops_before_first_query(self):
        teacher = FakeTeacher()
        with self.assertRaisesRegex(ValueError, "五行"):
            simulate(teacher, damaged=True)
        self.assertFalse(teacher.calls)

    def test_invalid_choice_does_not_count_as_main(self):
        with self.assertRaisesRegex(ValueError, "教师选令"):
            simulate(FakeTeacher("CLOSE"))


if __name__ == "__main__":
    unittest.main()
