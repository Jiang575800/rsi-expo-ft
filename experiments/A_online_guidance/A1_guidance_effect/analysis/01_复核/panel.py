"""固定候选上的选令复核。只把观察帧交给教师，人工判断仅用于评分。"""

import json
import re
from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from random import Random

ORDER_SEED = 42
UNLABELED = "38-42-125"


def _frames(path):
    """原图每行左侧为固定相机，右侧为腕部相机。重编码时不携带注释或文件名。"""
    from PIL import Image

    frames = []
    raw = path.read_bytes()
    with Image.open(BytesIO(raw)) as panel:
        width, height = panel.size
        if panel.format != "PNG" or height % 5 or width != 2 * (height // 5):
            raise ValueError(f"{path.name} 应为五行两列等大正方形视图")
        side = height // 5
        if not 0 < side <= 512:
            raise ValueError("视图尺寸越界")
        for i in (0, 2, 4):
            row = panel.crop((0, side * i, width, side * (i + 1))).convert("RGB")
            row.info.clear()
            stream = BytesIO()
            row.save(stream, format="PNG")
            frames.append(stream.getvalue())
    return frames, sha256(raw).hexdigest()


def _labels(judgments):
    labels = {}
    for name, verdict in judgments.items():
        if not re.fullmatch(r"[0-9]{2}-42-[0-9]{3}", name):
            raise ValueError(f"候选编号非法 {name}")
        allowed, reason = verdict["通过"], verdict["原因"]
        if type(allowed) is not bool or not isinstance(reason, str) or not reason:
            raise ValueError(f"人工核验格式错误 {name}")
        if name == UNLABELED:
            if allowed or "未被选作" not in reason:
                raise ValueError("未选中候选的标注已改变，请复核")
            group = "未选中"
        elif allowed:
            group = "明确停滞" if "停滞了" in reason else "其他允许"
        elif any(
            word in reason
            for word in ("继续主命令", "继续主任务", "保持主任务", "保持原样")
        ):
            group = "明确保持"
        else:
            raise ValueError(f"不能将含糊标注计作明确保持 {name}")
        labels[name] = group
    if Counter(labels.values()) != {
        "明确停滞": 10,
        "其他允许": 4,
        "明确保持": 9,
        "未选中": 1,
    }:
        raise ValueError("固定输入集与预定人工分组不符")
    return labels


def _counts(rows):
    put = sum(r["选择"] == "PUT" for r in rows)
    return {
        "候选数": len(rows),
        "初态数": len({r["初态"] for r in rows}),
        "PUT": put,
        "MAIN": len(rows) - put,
        "选择PUT比例": put / len(rows),
    }


def evaluate_panel(folder, teacher):
    """固定顺序打乱候选。初态、种子和步号只供 teacher 本地记账，不进入模型输入。"""
    folder = Path(folder)
    judgments = json.loads((folder / "人工核验.json").read_bytes())["judgments"]
    labels = _labels(judgments)
    names = sorted(labels)
    Random(ORDER_SEED).shuffle(names)
    # 先检查全套图像，避免半途才发现缺图或格式不符。
    panels = {name: _frames(folder / "待核验候选" / (name + ".png")) for name in names}
    rows = []
    for name in names:
        init, seed, step = map(int, name.split("-"))
        frames, digest = panels[name]
        hashes = [sha256(image).hexdigest() for image in frames]
        receipt = teacher.ask(init, seed, step, "entry", frames)
        if receipt.get("choice") not in ("MAIN", "PUT") or not receipt.get(
            "request_hash"
        ):
            raise ValueError(f"教师选令或请求摘要无效 {name}")
        rows.append(
            {
                "原图摘要": digest,
                "候选": name,
                "初态": init,
                "策略种子": seed,
                "切点": step,
                "人工分组": labels[name],
                "选择": receipt["choice"],
                "请求摘要": receipt["request_hash"],
                "帧摘要": hashes,
                "回执": receipt,
            }
        )
    by_label = {
        label: _counts([r for r in rows if r["人工分组"] == label])
        for label in ("明确停滞", "其他允许", "明确保持", "未选中")
    }
    allow = _counts([r for r in rows if r["人工分组"] in ("明确停滞", "其他允许")])
    hold = by_label["明确保持"]
    ids = Counter(r["初态"] for r in rows)
    summary = {
        "总候选数": len(rows),
        "不同初态数": len(ids),
        "多次出现的初态": sorted(i for i, count in ids.items() if count > 1),
        "允许干预": allow,
        **by_label,
        "主评分候选数": allow["候选数"] + hold["候选数"],
        "与人工一致数": allow["PUT"] + hold["MAIN"],
        "漏报数": allow["MAIN"],
        "误报数": hold["PUT"],
        "允许干预命中率": allow["选择PUT比例"],
        "明确保持误报率": hold["选择PUT比例"],
    }
    return {
        "汇总": summary,
        "逐项": rows,
        "顺序种子": ORDER_SEED,
        "说明": "只评固定画面的选令，按候选计数。同一初态可有多个切点。明确停滞是允许干预的子集。未选中候选不计入主评分。",
    }
