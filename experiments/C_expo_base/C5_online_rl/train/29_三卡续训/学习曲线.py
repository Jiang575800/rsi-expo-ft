"""用 python3 -B 学习曲线.py 绘制同目录 CSV。依赖 PyMuPDF，支持逐个追加续训评估点。"""

import argparse
import csv
import json
from pathlib import Path



ROOT = Path(__file__).resolve().parent
PLAN = [("U000", 0, 0), ("U032", 21, 32)] + [
    (f"E{n:03d}", n, 3 * (n - 10)) for n in (60, 120, 180, 210, 240, 270, 300)
]


def read_points(data=ROOT, summary=None):
    """检查每个已完成的测点。U032 在第 21 局的局末更新中间。"""
    with (summary or data / "学习曲线.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if summary:
        rows = [dict(r, EXPO成功=r["EXPO留出成功"]) for r in rows
                if r["时点"] not in ("E180R", "E300A") and r["评估种子"] == "42"]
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


def render(points, training=False, receipts=ROOT / "评估回执", summary=None, output=ROOT):
    import fitz
    if summary:
        with summary.open(encoding="utf-8-sig", newline="") as stream:
            reload_score = next((int(r["EXPO留出成功"]) for r in csv.DictReader(stream)
                                 if r["时点"] == "E180R" and r["评估种子"] == "42"), None)
    else:
        path = receipts / "E180R.json"
        reload_score = json.loads(path.read_text())["complete"]["scores"]["expo"] if path.exists() else None
    output.mkdir(exist_ok=True, parents=True)
    assert reload_score is not None or points[-1][0] <= 180
    original = dict(points)[180]
    pivot = next(i for i, (ep, _) in enumerate(points) if ep == 180)
    if reload_score is not None and not training:
        points = points[:pivot+1] + [(180, reload_score)] + points[pivot+1:]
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
    title = '训练成功率' if training else '测试成功率'
    label(34, 43, f"任务 5    {title}随训练局数的变化", 25, ink, heavy=True)
    label(34, 72, "机器人把布丁放进最上层的抽屉，再关好抽屉，就算成功。", 16)
    last_title = f"第 {last-29}–{last} 局训练" if training else f"第 {last} 局后测试"
    label(884, 30, f"{last_title}   {score}/30", 14, align=1)
    label(886, 71, f"{score / 30:.1%}", 36, blue, 1, "BOLD")
    line(34, 90, 886, 90)

    page.draw_rect(fitz.Rect(pos(x(180), top), pos(x(300), bottom)), color=None, fill=rgb(region))
    label(left, 125, title, 15, ink, heavy=True)
    label(x(110), 125, "最近 30 局的成功比例" if training else "每练 60 局测试一次", 15, align=0.5)
    label(x(240), 125, "读档后继续训练" if training else "读档后每练 30 局测试一次", 15, blue, 0.5)
    for pct in range(0, 101, 20):
        ordinate = y(pct * 30 / 100)
        line(left, ordinate, x(300), ordinate, grid if pct else "#9DAFBC")
        label(left - 14, ordinate + 4.5, f"{pct}%", 13, gray, 1, "NUM")
    for ep in sorted(set(range(0, 301, 30)) if training else set([n for n,_ in points])):
        line(x(ep), bottom, x(ep), bottom + 5, "#9DAFBC")
        label(x(ep), 447, str(ep), 13, ink if ep == 180 else gray, 0.5,
              "BOLD" if ep == 180 else "NUM")
    label(x(150), 473, "训练局数", 16, ink, 0.5)
    line(x(180), top, x(180), bottom, "#89A9BD", 1.25, "[2 2] 0")
    if not training:
        line(left, y(baseline), x(300), y(baseline), amber, 1.5, "[4 3] 0")
        label(867, y(baseline) - 3, "初始", 13, amber)
        label(867, y(baseline) + 15, f"{baseline / 30:.0%}", 15, amber, 0, "BOLD")

    # 折线只连接实测点，横坐标保留原局距。以菱形区分按更新次数触发的测点。
    coords = [pos(x(ep), y(wins)) for ep, wins in points]
    for part in ((coords,) if training else (coords[:pivot+1], coords[pivot+1:])):
        if len(part) > 1:
            page.draw_polyline(part, color=rgb(blue), width=(2.3 if training else 2.9) * ratio, lineJoin=1)
    for i, (ep, wins) in enumerate(points):
        if training and ep % 30: continue
        cx, cy = x(ep), y(wins)
        style = dict(fill=rgb(blue), color=(1, 1, 1), width=1.6 * ratio)
        if not training and i == pivot + 1 and reload_score is not None:
            page.draw_rect(fitz.Rect(pos(cx-5.5,cy-5.5), pos(cx+5.5,cy+5.5)),
                           color=rgb(blue), fill=(1,1,1), width=2*ratio)
        elif ep == 21:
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
        if ep == 180 and reload_score is not None and not training:
            above = wins == max(original, reload_score)
        gap = 0
        if training:
            near = [k for t,k in points if abs(t-ep)<=10]
            above = wins >= (max(near)+min(near)) / 2
            gap = max(0,(max(near)-wins if above else wins-min(near))*(bottom-top)/30-5)
        tx, ty = cx + (15 if ep == 0 else 0), cy + (-13-gap if above else 25+gap)
        text = (f"{wins/30:.0%}" if wins%3==0 else f"{wins/30:.1%}")
        pad = fonts["BOLD"].text_length(text, fontsize=16) / 2 + 2
        # 在标签背后遮掉网格线，同时保留续训区的底色。
        box = fitz.Rect(pos(tx - pad, ty - 13), pos(tx + pad, ty + 2))
        page.draw_rect(box, color=None, fill=(1, 1, 1))
        shaded = box & fitz.Rect(pos(x(180), top), pos(x(300), bottom))
        if not shaded.is_empty:
            page.draw_rect(shaded, color=None, fill=rgb(region))
        label(tx, ty, text, 16, ink, 0.5, "BOLD")

    line(34, 488, 886, 488)
    if training:
        label(34, 512, "每训练一局，就统计最近 30 局里成功了几局。前 29 局还没凑足 30 局，图上留空。", 14)
        label(34, 533, "例如，第 60 局的点只计算第 31–60 局。圆点每隔 30 局标一次，方便比较不同阶段。", 14)
    else:
        label(34, 512, "每次都用同样的 30 个场景测试。菱形是第 21 局时的额外测试。虚线标出训练前的成绩。", 14)
        if reload_score is not None:
            label(34, 533, f"第 180 局停下时成功 {original} 次，重新读档后成功 {reload_score} 次。空心方块表示读档后的成绩。", 14)
    doc.set_metadata({"title": "任务 5 "+title, "subject": f"C 组截至第 {last} 局"})
    doc.subset_fonts()
    pdf_data = doc.tobytes(garbage=4, deflate=True)
    doc.close()
    # 从最终 PDF 栅格化，保证两种格式的版式完全一致。
    with fitz.open(stream=pdf_data, filetype="pdf") as proof:
        png = proof[0].get_pixmap(dpi=300, alpha=False).tobytes("png")
    filename = "训练成功率" if training else "学习曲线"
    (output / f"{filename}.pdf").write_bytes(pdf_data)
    (output / f"{filename}.png").write_bytes(png)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data-dir", type=Path, default=ROOT, help="私有分析 CSV 目录")
    cli.add_argument("--receipts", type=Path, default=ROOT / "评估回执", help="续训回执目录")
    cli.add_argument("--summary", type=Path, help="仅读公开汇总表重绘主评曲线")
    cli.add_argument("--output-dir", type=Path, default=ROOT, help="图表输出目录")
    args = cli.parse_args()
    render(read_points(args.data_dir, args.summary), receipts=args.receipts,
           summary=args.summary, output=args.output_dir)
    if args.summary is None:
        with (args.data_dir / "训练逐局.csv").open(encoding="utf-8-sig", newline="") as stream:
            training = [(int(r["训练局数"]), int(r["最近30局成功"]))
                        for r in csv.DictReader(stream) if r["最近30局成功"]]
        render(training, True, receipts=args.receipts, output=args.output_dir)
