"""绘制逐局训练成功率与固定初态留出评估。运行 python3 -B 训练与评估.py。"""

import csv
import json
from pathlib import Path

import fitz
from 学习曲线 import read_points


ROOT = Path(__file__).resolve().parent
W = 30
BOUNDARY = 180


def read_training():
    """每个窗口包含截至当前局的 30 局。前 29 局只核账，保留空白。"""
    with (ROOT / "训练逐局.csv").open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not BOUNDARY <= len(rows) <= 300:
        raise ValueError("需要 180 到 300 条完整训练记录。")
    outcomes, curve = [], []
    binary = {"1": 1, "0": 0, "true": 1, "false": 0, "成功": 1, "失败": 0}
    total = 0
    for i, row in enumerate(rows, 1):
        won = binary.get(row["本局成功"].strip().lower())
        if i != int(row["训练局数"]) or won is None:
            raise ValueError(f"第 {i} 局的顺序或成败标记有误。")
        outcomes.append(won)
        total += won
        if total != int(row["累计成功"]):
            raise ValueError(f"第 {i} 局的累计成功数有误。")
        if i < W:
            if row["最近30局成功"].strip() or row["最近30局成功率"].strip():
                raise ValueError("未满 30 局时须留空。")
            continue
        k = sum(outcomes[-W:])
        if int(row["最近30局成功"]) != k:
            raise ValueError(f"第 {i} 局的窗口计数有误。")
        curve.append((i, k))
    return curve


def read_reload():
    path = ROOT / "评估回执" / "E180R.json"
    if not path.exists():
        return None
    result = json.loads(path.read_text(encoding="utf-8-sig"))["complete"]["scores"]["expo"]
    if type(result) is not int or not 0 <= result <= W:
        raise ValueError("第 180 局重载评估计数错误。")
    return result


def draw(training, test, reload_score):
    """第 180 局两份留出评估分开连线。续训最初 29 个训练窗口会跨过重载点。"""
    last, recent = training[-1]
    last_eval, test_wins = test[-1]
    if last_eval > last:
        raise ValueError("评估时点超过训练记录，请核对两份 CSV。")
    end = ((last + W - 1) // W) * W
    original = dict(test)[BOUNDARY]
    ink, gray, azure, teal = "#102F45", "#476276", "#006AA8", "#007569"
    grid, region, ref = "#D6E2EA", "#E8F3FB", "#995217"
    doc = fitz.open()
    scale = 0.6
    page = doc.new_page(width=960 * scale, height=806 * scale)
    fonts = {k: fitz.Font(n) for k, n in (("CN", "china-s"), ("NUM", "helv"), ("B", "hebo"))}
    for key, font in fonts.items():
        page.insert_font(fontname=key, fontbuffer=font.buffer)

    def rgb(code):
        return tuple(c / 255 for c in bytes.fromhex(code[1:]))

    def pos(a, b):
        return fitz.Point(a * scale, b * scale)

    def label(a, b, message, size=14, color=gray, align=0, font="CN", bold=False):
        width = fonts[font].text_length(message, fontsize=size)
        page.insert_text(pos(a - width * align, b), message, fontname=font, fontsize=size * scale,
                         color=rgb(color), render_mode=2 if bold else 0, border_width=0.024)

    def line(a, b, c, d, color=grid, width=1, dash=None):
        page.draw_line(pos(a, b), pos(c, d), color=rgb(color), width=width * scale, dashes=dash)

    def square(cx, cy, r, edge, fill, width=1.6):
        page.draw_rect(fitz.Rect(pos(cx-r, cy-r), pos(cx+r, cy+r)), color=rgb(edge),
                       fill=rgb(fill), width=width * scale)

    left, right, height = 78, 875, 210

    def x(ep):
        return left + (right - left) * ep / end

    def y(top, score):
        return top + height * (1 - score / W)

    def axes(top):
        bottom = top + height
        shaded = fitz.Rect(pos(x(BOUNDARY), top), pos(right, bottom))
        if end > BOUNDARY:
            page.draw_rect(shaded, color=None, fill=rgb(region))
        for pct in range(0, 101, 20):
            cy = y(top, W * pct / 100)
            line(left, cy, right, cy, grid if pct else "#99ACBC")
            label(left - 13, cy + 4.5, f"{pct}%", 13, gray, 1, "NUM")
        for n in range(0, end + 1, W):
            line(x(n), bottom, x(n), bottom + 5, "#99ACBC")
            label(x(n), bottom + 39, str(n), 13, ink if n == BOUNDARY else gray,
                  0.5, "B" if n == BOUNDARY else "NUM")
        if end > BOUNDARY:
            line(x(BOUNDARY), top, x(BOUNDARY), bottom, "#739AB4", 1.3, "[2 2] 0")
        return shaded

    def series(top, points, color, width):
        if len(points) > 1:
            page.draw_polyline([pos(x(n), y(top, k)) for n, k in points],
                               color=rgb(color), width=width * scale, lineJoin=1)

    def point(top, n, k, color, mark="circle", radius=5.7):
        a, b = x(n), y(top, k)
        style = dict(fill=rgb(color), color=(1, 1, 1), width=1.6 * scale)
        if mark == "diamond":
            page.draw_polyline([pos(a, b-8), pos(a+8, b), pos(a, b+8), pos(a-8, b)],
                               closePath=True, **style)
        elif mark == "reload":
            square(a, b, radius, color, "#FFFFFF", 1.9)
        else:
            page.draw_circle(pos(a, b), radius * scale, **style)

    def count(top, n, k, above, shaded, dx=0, clearance=0):
        a, b = x(n) + dx, y(top, k) + (-12 - clearance if above else 23 + clearance)
        s = f"{k}/{W}"
        half = fonts["B"].text_length(s, fontsize=15) * 0.5 + 2
        area = fitz.Rect(pos(a-half, b-13), pos(a+half, b+2))
        page.draw_rect(area, color=None, fill=(1, 1, 1))
        overlap = area & shaded
        if not overlap.is_empty:
            page.draw_rect(overlap, color=None, fill=rgb(region))
        label(a, b, s, 15, ink, 0.5, "B")

    # 两个最新成绩分别注明局数，训练中间时刻不会将旧评估当作新成绩。
    label(34, 43, "任务 5   EXPO 训练与留出评估", 25, ink, bold=True)
    label(34, 71, "C 组   ·   冻结 VLA   ·   将布丁放入顶层抽屉并关好", 15)
    test_title = "留出原测" if last_eval == BOUNDARY and reload_score is not None else "留出评估"
    for a, n, title, score, color in [(716, last, "近 30 局训练", recent, azure),
                                      (923, last_eval, test_title, test_wins, teal)]:
        label(a, 31, f"第 {n} 局  ·  {title}", 14, gray, 1)
        label(a, 72, f"{score/W:.1%}", 34, color, 1, "B")
    line(34, 90, 925, 90)

    a, b = 153, 479
    label(34, 125, "01   训练成功率", 18, azure, bold=True)
    label(198, 125, "最近 30 局，每训练 1 局滑动一次", 14)
    if end > BOUNDARY:
        square(703, 119, 6.5, "#99B9CB", region, 1)
        label(719, 125, "浅蓝底为第 180 局后续训", 14, azure)
    shaded = axes(a)
    # 训练曲线仅由逐局成败计算。每个整 30 局刻度的标注对应不重叠的区间。
    series(a, [(n, k) for n, k in training if n <= BOUNDARY], azure, 2.25)
    series(a, [(n, k) for n, k in training if n > BOUNDARY], azure, 2.25)
    if last > BOUNDARY and last % W:
        point(a, last, recent, azure, radius=3.3)
    for n, k in training:
        if n % W:
            continue
        near = [s for t, s in training if abs(x(t)-x(n)) < 25]
        above = k >= (max(near) + min(near)) / 2
        distance = max(near) - k if above else k - min(near)
        clearance = max(0, height * distance / W - 4)
        point(a, n, k, azure)
        count(a, n, k, above, shaded, clearance=clearance)

    label(34, 449, "02   留出成功率", 18, teal, bold=True)
    label(198, 449, "完整 EXPO，固定初态 20–49", 14)
    if reload_score is not None:
        note = (f"第 180 局原测与重载均为 {original}/30，合并显示" if reload_score == original
                else f"第 180 局原测 {original}/30，重载 {reload_score}/30")
        square(603, 443, 5, teal, "#FFFFFF")
        label(618, 449, note, 14, ink)
    shaded = axes(b)
    baseline = test[0][1]
    line(left, y(b, baseline), right, y(b, baseline), ref, 1.35, "[4 3] 0")
    label(right+24, y(b, baseline)-3, "初始", 13, ref)
    label(right+24, y(b, baseline)+15, f"{baseline/W:.0%}", 15, ref, 0, "B")
    before = [(n, k) for n, k in test if n <= BOUNDARY]
    after = [(n, k) for n, k in test if n > BOUNDARY]
    if reload_score is not None:
        after.insert(0, (BOUNDARY, reload_score))
    for points in (before, after):
        series(b, points, teal, 2.6)
    for phase, points in enumerate((before, after)):
        for i, (n, k) in enumerate(points):
            if phase and n == BOUNDARY and reload_score == original:
                continue
            neighbors = [points[j][1] for j in (i-1, i+1) if 0 <= j < len(points)]
            above = not neighbors or k >= sum(neighbors) / len(neighbors)
            if 0 < abs(k - baseline) <= 3:
                above = k > baseline
            shape = "diamond" if n == 21 else "circle"
            radius = 5.7
            if n == BOUNDARY and reload_score is not None:
                if phase or reload_score == original:
                    shape = "reload"
                if reload_score != original:
                    above = k == max(original, reload_score)
                    if abs(original - reload_score) == 1:
                        radius = 3
            point(b, n, k, teal, shape, radius)
            count(b, n, k, above, shaded, 18 if n == 0 else 0)
    label((left+right)/2, 752, "训练局数（含 10 局预热）", 15, ink, 0.5)
    line(34, 765, 925, 765)
    label(34, 790, "训练满 30 局后开始统计。留出评估的菱形为第 21 局内第 32 次外层更新（U032）。训练种子 842，评估种子 42。", 13)
    doc.set_metadata({"title": "任务 5 EXPO 训练与留出评估", "subject": f"C 组截至第 {last} 局"})
    doc.subset_fonts()
    pdf = doc.tobytes(garbage=4, deflate=True)
    doc.close()
    with fitz.open(stream=pdf, filetype="pdf") as rendered:
        png = rendered[0].get_pixmap(dpi=300, alpha=False).tobytes("png")
    (ROOT / "训练与评估.pdf").write_bytes(pdf)
    (ROOT / "训练与评估.png").write_bytes(png)


if __name__ == "__main__":
    draw(read_training(), read_points(), read_reload())
