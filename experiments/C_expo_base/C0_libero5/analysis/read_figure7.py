"""从指定版本 FASTER 论文 PDF 第 9 页图 7 上排读取 EXPO 近似值，输出 CSV。

需要 PyMuPDF（已核验 1.27.2.3）。源文件 https://arxiv.org/pdf/2604.19730v1
用法：python3 read_figure7.py FASTER.pdf > paper.csv
"""
import argparse
import csv
import hashlib
from pathlib import Path
import sys

import fitz

PDF_SHA256 = "3ccdef30bc7ae7313093a32af57fc997f9cfbdd5a68b233891dafb01456d6c23"
# 依照原图从左到右，每一面板记录任务号、相邻 x 轴刻度差和最后一个完整测点。
PANELS = [(29, 15000, 60000), (28, 4000, 18000), (60, 8000, 34000),
          (79, 4000, 20000), (2, 4000, 16000)]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_points(pdf):
    require(hashlib.sha256(pdf.read_bytes()).hexdigest() == PDF_SHA256, "PDF 与参考版本不符")
    with fitz.open(pdf) as doc:
        paths = doc[8].get_drawings(extended=True)
    # 排除下排按 FLOPs 绘制的曲线、图例、阴影填充和 FASTER-EXPO 折线。
    indices = [
        i for i, line in enumerate(paths)
        if line["type"] == "s" and line["rect"].y1 < 125 and len(line["items"]) > 1
        and tuple(round(v * 255) for v in line["color"]) == (145, 134, 119)
    ]
    require(len(indices) == len(PANELS), "未识别出五条 EXPO 曲线")
    for (task, interval, last), i in zip(PANELS, indices):
        require(paths[i - 1]["type"] == "clip", "无法识别图框")
        box = paths[i - 1]["scissor"]
        ticks = [e["rect"] for e in paths[:i] if e["type"] == "fs"]
        xs = sorted(r.x0 for r in ticks if r.width == 0 and abs(r.y0 - box.y1) < .001
                    and box.x0 - .001 <= r.x0 <= box.x1 + .001)
        ys = sorted(r.y0 for r in ticks if r.height == 0 and abs(r.x1 - box.x0) < .001)
        require(len(xs) >= 5 and len(ys) == 6, f"任务 {task} 刻度数量异常")
        scale = interval * (len(xs) - 1) / (xs[-1] - xs[0])
        lines = paths[i]["items"]
        require(all(segment[0] == "l" for segment in lines), "折线结构异常")
        points = [lines[0][1]] + [segment[2] for segment in lines]
        visible = [p for p in points if box.x0 - .001 <= p.x <= box.x1 + .001]
        require(len(visible) == 1 + last // 2000, f"任务 {task} 测点数异常")
        for j, p in enumerate(visible):
            step = (p.x - xs[0]) * scale
            rate = (ys[-1] - p.y) / (ys[-1] - ys[0])
            require(abs(step - 2000 * j) < 1 and 0 <= rate <= 1, "测点超出预期范围")
            yield task, round(step), f"{rate:.3f}"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pdf", type=Path)
    points = list(read_points(cli.parse_args().pdf))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["task", "step", "rate"])
    writer.writerows(points)
