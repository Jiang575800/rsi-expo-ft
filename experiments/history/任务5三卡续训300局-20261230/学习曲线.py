"""用 python3 -B 学习曲线.py 绘制同目录 CSV。依赖 PyMuPDF，支持逐个追加续训评估点。"""

import csv
from pathlib import Path

import fitz


ROOT = Path(__file__).resolve().parent
PLAN = [("U000", 0, 0), ("U032", 21, 32)] + [
    (f"E{n:03d}", n, 3 * (n - 10)) for n in (60, 120, 180, 210, 240, 270, 300)
]


def read_points():
    """检查每个已完成的测点。U032 在第 21 局的局末更新中间。"""
    with (ROOT / "学习曲线.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not 5 <= len(rows) <= len(PLAN):
        raise ValueError("请提供从 U000 至 E180 的原始测点，再依次追加续训测点。")
    points = []
    previous = -1
    for row, (tag, episode, updates) in zip(rows, PLAN):
        if (row["时点"], int(row["训练局数"]), int(row["外层更新"])) != (tag, episode, updates):
            raise ValueError(f"评估顺序或更新时点不符，应为 {tag}。")
        steps, wins, count = (int(row[k]) for k in ("环境步", "EXPO成功", "评估局数"))
        if steps <= previous or count != 30 or not 0 <= wins <= count:
            raise ValueError(f"{tag} 的步数或评估计数有误。")
        points.append((episode, wins))
        previous = steps
    return points


def render(points):
    ink, gray, blue = "#112D43", "#486175", "#006AA8"
    amber, grid, region = "#995217", "#D9E3EA", "#EEF6FA"
    ratio = 0.6
    doc = fitz.open()
    page = doc.new_page(width=920 * ratio, height=545 * ratio)
    fonts = {k: fitz.Font(name) for k, name in
             [("CN", "china-s"), ("NUM", "helv"), ("BOLD", "hebo")]}
    for k, font in fonts.items():
        page.insert_font(fontname=k, fontbuffer=font.buffer)

    def rgb(code):
        return tuple(value / 255 for value in bytes.fromhex(code[1:]))

    def pos(x, y):
        return fitz.Point(x * ratio, y * ratio)

    def label(x, y, s, size=13, color=gray, align=0, font="CN", heavy=False):
        width = fonts[font].text_length(s, fontsize=size)
        page.insert_text(pos(x - align * width, y), s, fontname=font, fontsize=size * ratio,
                         color=rgb(color), render_mode=2 if heavy else 0, border_width=0.024)

    def line(x1, y1, x2, y2, color=grid, width=1, dash=None):
        page.draw_line(pos(x1, y1), pos(x2, y2), color=rgb(color), width=width * ratio, dashes=dash)

    # 满分、零分时也在绘图区外给点标签留出位置。
    left, top, bottom = 73, 155, 409 if min(w for _, w in points) < 3 else 424

    def x(ep):
        return left + 2.55 * ep

    def y(wins):
        return bottom - (bottom - top) * wins / 30

    last, score = points[-1]
    baseline = points[0][1]
    label(34, 43, "任务 5   完整 EXPO 学习曲线", 26, ink, heavy=True)
    label(34, 72, "C 组   ·   冻结 VLA   ·   将布丁放入顶层抽屉并关好", 15)
    label(884, 30, f"第 {last} 局留出成功率", 14, align=1)
    label(886, 71, f"{score / 30:.1%}", 36, blue, 1, "BOLD")
    line(34, 90, 886, 90)

    page.draw_rect(fitz.Rect(pos(x(180), top), pos(x(300), bottom)), color=None, fill=rgb(region))
    label(left, 125, "留出成功率", 14, ink, heavy=True)
    label(x(110), 125, "原训练   ·   每 60 局评估", 14, align=0.5)
    label(x(240), 125, "续训   ·   每 30 局评估", 14, blue, 0.5)
    for pct in range(0, 101, 20):
        ordinate = y(pct * 30 / 100)
        line(left, ordinate, x(300), ordinate, grid if pct else "#9DAFBC")
        label(left - 14, ordinate + 4.5, f"{pct}%", 13, gray, 1, "NUM")
    for ep in range(0, 301, 30):
        line(x(ep), bottom, x(ep), bottom + 5, "#9DAFBC")
        label(x(ep), 447, str(ep), 13, ink if ep == 180 else gray, 0.5,
              "BOLD" if ep == 180 else "NUM")
    label(x(150), 471, "已完成的训练局数（含 10 局预热）", 14, ink, 0.5)
    line(x(180), top, x(180), bottom, "#89A9BD", 1.25, "[2 2] 0")
    line(left, y(baseline), x(300), y(baseline), amber, 1.5, "[4 3] 0")
    label(857, y(baseline) - 3, "初始", 13, amber)
    label(857, y(baseline) + 15, f"{baseline / 30:.0%}", 15, amber, 0, "BOLD")

    # 折线只连接实测点，横坐标保留原局距。以菱形区分按更新次数触发的测点。
    coords = [pos(x(ep), y(wins)) for ep, wins in points]
    page.draw_polyline(coords, color=rgb(blue), width=2.9 * ratio, lineJoin=1)
    for i, (ep, wins) in enumerate(points):
        cx, cy = x(ep), y(wins)
        style = dict(fill=rgb(blue), color=(1, 1, 1), width=1.6 * ratio)
        if ep == 21:
            page.draw_polyline([pos(cx, cy - 8), pos(cx + 8, cy), pos(cx, cy + 8),
                                pos(cx - 8, cy)], closePath=True, **style)
        else:
            page.draw_circle(coords[i], 6.3 * ratio, **style)
        # 优先放在折点外侧，靠近参照线时移至远离参照线的一侧。
        adjacent = [points[j][1] for j in (i - 1, i + 1) if 0 <= j < len(points)]
        above = wins >= sum(adjacent) / len(adjacent)
        if 0 < abs(wins - baseline) <= 3:
            above = wins > baseline
        if wins >= 28 or wins <= 2:
            above = wins >= 28
        tx, ty = cx + (17 if ep == 0 else 0), cy + (-13 if above else 24)
        text = f"{wins}/30"
        pad = fonts["BOLD"].text_length(text, fontsize=15) / 2 + 2
        # 在标签背后遮掉网格线，同时保留续训区的底色。
        box = fitz.Rect(pos(tx - pad, ty - 13), pos(tx + pad, ty + 2))
        page.draw_rect(box, color=None, fill=(1, 1, 1))
        shaded = box & fitz.Rect(pos(x(180), top), pos(x(300), bottom))
        if not shaded.is_empty:
            page.draw_rect(shaded, color=None, fill=rgb(region))
        label(tx, ty, text, 15, ink, 0.5, "BOLD")

    line(34, 488, 886, 488)
    label(34, 512, "各点均测试相同的 30 个初态（20–49）。训练种子 842，评估种子 42。", 13)
    label(34, 533, "菱形为第 21 局内第 32 次外层更新（U032）。连线仅提示趋势，未估计跨训练种子的波动。", 13)
    doc.set_metadata({"title": "任务 5 完整 EXPO 学习曲线", "subject": f"C 组截至第 {last} 局"})
    doc.subset_fonts()
    output = doc.tobytes(garbage=4, deflate=True)
    doc.close()
    # 从最终 PDF 栅格化，保证两种格式的版式完全一致。
    with fitz.open(stream=output, filetype="pdf") as proof:
        png = proof[0].get_pixmap(dpi=300, alpha=False).tobytes("png")
    (ROOT / "学习曲线.pdf").write_bytes(output)
    (ROOT / "学习曲线.png").write_bytes(png)


if __name__ == "__main__":
    render(read_points())
