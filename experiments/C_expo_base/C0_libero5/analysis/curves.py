"""用三张公开 CSV 重绘五项任务的训练曲线、固定评估和图 7 参考线。

使用 Python 3.12 和 PyMuPDF 1.27.2.3。输出到不存在的目录。--pdf 可额外生成矢量版。
"""
import argparse
import csv
from pathlib import Path

import fitz

HERE = Path(__file__).resolve().parent
TASKS = {
    29: "厨房 5 · 黑碗放进顶层抽屉",
    28: "厨房 5 · 关上顶层抽屉",
    60: "客厅 4 · 左侧黑碗放入托盘",
    79: "书房 2 · 书放入收纳架左格",
    2: "厨房 10 · 黑碗放进顶层抽屉",
}
INK, MUTED, LINE = "#132F44", "#496175", "#D9E2E9"
BLUE, ORANGE, PLUM = "#006F9F", "#B74404", "#634B81"


def color(hexcode):
    return tuple(bytes.fromhex(hexcode[1:])[i] / 255 for i in range(3))


def rows(folder, name, task):
    with (folder / name).open(encoding="utf-8", newline="") as f:
        return [r for r in csv.DictReader(f) if int(r["task"]) == task]


def draw(task, source, out, pdf):
    train = rows(source, "train.csv", task)
    tests = rows(source, "eval.csv", task)
    paper = rows(source, "paper.csv", task)
    a = [(int(r["episode"]), float(r["rolling30_rate"])) for r in train if r["rolling30_rate"]]
    b = [(int(r["step"]), int(r["wins"]) / int(r["trials"])) for r in tests]
    c = [(int(r["step"]), float(r["rate"])) for r in paper]
    if not a or not b or len(c) < 2 or b[-1][0] > 2000:
        raise ValueError("测点范围不符，请先检查数据并按需扩展坐标轴")
    doc = fitz.open()
    page = doc.new_page(width=1160, height=390)
    fonts = {k: fitz.Font(v) for k, v in (("cn", "china-s"), ("reg", "helv"), ("bold", "hebo"))}
    for key, font in fonts.items():
        page.insert_font(fontname=key, fontbuffer=font.buffer)

    def text(x, y, value, size=17, shade=MUTED, align=0, strong=False):
        font = ("bold" if strong else "reg") if value.isascii() else "cn"
        start = x - align * fonts[font].text_length(value, fontsize=size)
        page.insert_text((start, y), value, fontsize=size, fontname=font, color=color(shade),
                         render_mode=2 if strong and font == "cn" else 0, border_width=0.021)

    def line(x1, y1, x2, y2, shade=LINE, width=1):
        page.draw_line((x1, y1), (x2, y2), color=color(shade), width=width)

    def point(x, y, shade, radius, square=False):
        if square:
            page.draw_rect((x-radius, y-radius, x+radius, y+radius), color=(1, 1, 1),
                           fill=color(shade), width=1.5)
        else:
            page.draw_circle((x, y), radius, color=(1, 1, 1), fill=color(shade), width=1.5)

    def polyline(coords, shade, width):
        page.draw_polyline(coords, color=color(shade), width=width, lineJoin=1, lineCap=1)

    def height(v):
        return 277 - 159 * v

    def axes(left, right, title, shade):
        text((left+right)/2, 91, title, 20, shade, 0.5, True)
        for value in [0, 0.25, 0.50, 0.75, 1]:
            y = height(value)
            line(left, y, right, y, LINE, 1 if value in (0, 1) else 0.65)
            if value in (0, 0.50, 1):
                text(left-10, y+5, f"{value:.0%}", 15, MUTED, 1)

    text(30, 40, f"任务 {task}   {TASKS[task]}", 25, INK, strong=True)
    text(1125, 39, f"训练 {len(train)} 局   /   评估 {len(b)} 轮", 18, MUTED, 1)
    line(30, 57, 1128, 57)
    line(467, 80, 467, 362)
    line(786, 80, 786, 362)
    axes(83, 433, "训练成功率 · 最近 30 局", BLUE)
    scale = lambda episode: 83 + 350 * (episode-30) / (a[-1][0]-30)
    curve = [(scale(ep), height(rate)) for ep, rate in a]
    polyline(curve, BLUE, 3.3)
    for ep, value in [a[0], a[-1]]:
        point(scale(ep), height(value), BLUE, 5)
    for ep in [30, (30+len(train))//2, len(train)]:
        text(scale(ep), 300, f"{ep}", 16, MUTED, 0.5)
    text(258, 327, "已完成的训练局数", 16, MUTED, 0.5)
    text(258, 362, f"首窗 {round(30*a[0][1])}/30    末窗 {round(30*a[-1][1])}/30",
         18, BLUE, 0.5, True)

    axes(544, 750, "固定评估 · 每轮 20 局", ORANGE)
    for x, label in [(570, "0"), (724, "2,000")]:
        text(x, 300, label, 16, MUTED, 0.5)
    for step, value in b:
        x = 570 if step == 0 else 724
        y = height(value)
        point(x, y, ORANGE, 7, True)
        text(x, y-15, f"{value:.0%}", 20, ORANGE, 0.5, True)
    if len(b) == 1:
        text(724, height(0.5)+6, "未测", 17, MUTED, 0.5)
    text(647, 327, "本次脚本步", 16, MUTED, 0.5)
    text(647, 362, "仅有训练前初测" if len(b) == 1 else "   →   ".join(
             f"{r['wins']}/{r['trials']}" for r in tests),
         18, ORANGE, 0.5, True)

    axes(862, 1117, "论文图 7 · EXPO 读数", PLUM)
    end = c[-1][0]
    curve = [(862 + 255*step/end, height(rate)) for step, rate in c]
    polyline(curve, PLUM, 2.6)
    for x, y in curve:
        point(x, y, PLUM, 3.8)
    for step in (0, end//2, end):
        text(862+255*step/end, 300, f"{step:,}", 16, MUTED, 0.5)
    text(989, 327, "Env Steps", 16, MUTED, 0.5)
    text(989, 362, f"图内末点约 {c[-1][1]:.1%}", 18, PLUM, 0.5, True)
    page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False).save(out / f"task{task}.png")
    if pdf:
        doc.subset_fonts()
        doc.save(out / f"task{task}.pdf", garbage=4, deflate=True)
    doc.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE.parent / "results")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pdf", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    for task in TASKS:
        draw(task, args.data, args.out, args.pdf)


if __name__ == "__main__":
    main()
