"""仅接收双视角图像，记录请求摘要和实际 token。相同现场的相同判断只调用一次。"""

import base64
import hashlib
import json
import os
import re
import struct
import time
from io import BytesIO

from sol_transport import ResponsesTransport

MODEL = "gpt-6.2-sol"
EFFORT = "low"
VERSION = "sol-visual-1220-v1"
LIMITS = {
    "panel": 24,
    "smoke": 6,
    "locked": 42,
    "all-142": 210,
    "all-242": 210,
    "budget-342": 198,
    "budget-442": 198,
    "budget-542": 198,
}

COMMON = """机器人要关好柜子顶层抽屉，再把黑碗放到柜顶。以下三张双视角合图按时间从早到晚排列，间隔相同，左边为外部相机，右边为腕部相机。判断最近一段运动和当前状态。
MAIN 表示执行完整任务指令 close the top drawer of the cabinet and put the black bowl on top of it。
PUT 表示临时执行 put the black bowl on top of the cabinet。"""
QUESTIONS = {
    "entry": """当前使用 MAIN。只有确信抽屉已关好、黑碗尚未放好，而且机械臂没有朝抓碗持续推进、对准或自行恢复时，选 PUT 提醒它转向放碗。抽屉仍有缝隙、正在推进、已经持碗或无法判断时选 MAIN。""",
    "review": """当前使用 PUT。若黑碗已稳定抬起、已经放好、抽屉重新打开、需要回到整体目标或无法判断，选 MAIN 恢复完整任务。若抽屉已关且仍需继续接近、抓取或抬起黑碗，选 PUT 暂时维持子指令。""",
}


def frame_pair(obs):
    from PIL import Image

    views = [Image.fromarray(obs[k]) for k in ("image", "wrist_image")]
    w, h = views[0].size
    if not (w == h <= 512 and all(v.size == (w, h) and v.mode == "RGB" for v in views)):
        raise ValueError("两路相机必须是同尺寸 RGB 正方形画面")
    canvas = Image.new("RGB", (2 * w, h))
    for i, v in enumerate(views):
        canvas.paste(v, (w * i, 0))
    out = BytesIO()
    canvas.save(out, format="PNG")
    return out.getvalue()


def make_request(mode, frames):
    if len(frames) != 3 or mode not in QUESTIONS:
        raise ValueError("需要三帧和有效的选令阶段")
    content = [{"type": "input_text", "text": COMMON + "\n" + QUESTIONS[mode]}]
    for image in frames:
        if (
            not image.startswith(b"\x89PNG\r\n\x1a\n")
            or not 24 <= len(image) <= 2_000_000
        ):
            raise ValueError("无效输入图像")
        width, height = struct.unpack(">II", image[16:24])
        if not (0 < height <= 512 and width == 2 * height):
            raise ValueError("双视角布局不符")
        uri = "data:image/png;base64," + base64.b64encode(image).decode()
        content.append({"type": "input_image", "image_url": uri})
    return {
        "model": MODEL,
        "reasoning": {"effort": EFFORT},
        "store": False,
        "service_tier": "default",
        "max_output_tokens": 512,
        "input": [{"role": "user", "content": content}],
        "text": {
            "format": {
                "type": "json_schema",
                "name": "bowl_guide",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "choice": {"type": "string", "enum": ["MAIN", "PUT"]}
                    },
                    "required": ["choice"],
                    "additionalProperties": False,
                },
            }
        },
    }


def decode(body):
    if (
        not re.fullmatch(r"gpt-6\.2-sol(?:-\d{4}-\d\d-\d\d)?", str(body.get("model")))
        or body.get("status") != "completed"
        or body.get("service_tier") not in (None, "default")
        or (body.get("reasoning") or {}).get("effort", EFFORT) != EFFORT
    ):
        raise ValueError("模型、推理档或完成状态不符合设置")
    parts = [
        p
        for item in body["output"]
        if item["type"] == "message"
        for p in item["content"]
    ]
    if len(parts) != 1 or parts[0]["type"] != "output_text":
        raise ValueError("没有唯一有效的决策")
    result = json.loads(parts[0]["text"])
    if result not in ({"choice": "MAIN"}, {"choice": "PUT"}):
        raise ValueError("教师选择越界")
    return result["choice"]


class SolTeacher:
    def __init__(self, stage, output, transport=None):
        self.stage = stage
        self.transport = ResponsesTransport() if transport is None else transport
        self.journal = output / "Sol请求.jsonl"
        if self.journal.exists():
            raise ValueError("不得重复使用已有调用回执")
        self.limit = min(
            int(os.getenv("GUIDE_MAX_CALLS", LIMITS[stage])), LIMITS[stage]
        )
        if self.limit <= 0:
            raise ValueError("调用上限须为正")
        self.failed = False
        self.cache = {}
        self.calls = self.hits = self.inputs = self.outputs = 0
        self.seconds = 0.0

    def record(self, data):
        with self.journal.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(data, ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def ask(self, init_id, seed, step, mode, frames):
        if self.failed:
            raise RuntimeError("此前的请求失败，先核查回执")
        payload = make_request(mode, frames)
        key = (init_id, seed, step, mode)
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode()
        ).hexdigest()
        if key in self.cache:
            item = self.cache[key]
            if item["request_hash"] != digest:
                raise ValueError("相同判断点的双视角输入或询问文本不一致")
            self.hits += 1
            return {**item, "cached": True}
        if self.calls >= self.limit:
            raise RuntimeError("已达到本阶段调用上限，保留未完成标记")
        self.calls += 1
        row = {
            "init_id": init_id,
            "seed": seed,
            "step": step,
            "mode": mode,
            "request_hash": digest,
            "model": MODEL,
            "effort": EFFORT,
            "version": VERSION,
            "call": self.calls,
            "cached": False,
        }
        self.record({**row, "status": "pending"})
        start = time.monotonic()
        try:
            body = self.transport(payload)
            usage = body["usage"]
            for k in ("input_tokens", "output_tokens"):
                if type(usage[k]) is not int or usage[k] < 0:
                    raise ValueError("用量异常")
                row[k] = usage[k]
            row["choice"] = decode(body)
            row["actual_model"] = body["model"]
        except Exception:  # noqa: BLE001 — 只记失败，避免原始接口异常泄露请求内容
            self.failed = True
            self.record(
                {**row, "status": "failed", "seconds": time.monotonic() - start}
            )
            raise RuntimeError(
                "Sol 请求或回执异常，停止本组待核账，不代填指令"
            ) from None
        row.update(seconds=time.monotonic() - start, status="completed")
        self.record(row)
        self.cache[key] = row
        self.inputs += row["input_tokens"]
        self.outputs += row["output_tokens"]
        self.seconds += row["seconds"]
        return row.copy()

    def stats(self):
        return {
            "模型": MODEL,
            "推理强度": EFFORT,
            "版本": VERSION,
            "外部教师调用": self.calls,
            "复用次数": self.hits,
            "阶段调用上限": self.limit,
            "输入token": self.inputs,
            "输出token": self.outputs,
            "教师等待秒": self.seconds,
        }
