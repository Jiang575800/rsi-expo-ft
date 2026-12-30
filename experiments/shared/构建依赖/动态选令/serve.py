"""在线选令与事后标注。局末请求与下一局仿真可并行，学习前须收齐。"""

from link import ag, dp, live, label, OUT, upload, get
import json, zipfile, sys, time, threading, os
from concurrent.futures import ThreadPoolExecutor
from PIL import Image, ImageDraw
import io


def read(p):
    return json.loads(p.read_bytes())


def make_zoom(z, e, t):
    canvas = Image.new("RGB", (3 * 352, 2 * 342))
    draw = ImageDraw.Draw(canvas)
    for j, i in enumerate([0, *range(t - 4, t + 1)]):
        img = (
            Image.open(io.BytesIO(z.read(f"{e}-{i}.jpg")))
            .crop((102, 70, 256, 210))
            .resize((352, 320))
        )
        x, y = j % 3 * 352, j // 3 * 342
        draw.text((x + 5, y), f"step {i}", fill="white", font_size=16)
        canvas.paste(img, (x, y + 22))
    b = io.BytesIO()
    canvas.save(b, format="JPEG", quality=96)
    return b.getvalue()


from dispatch import MENU_IDS, due
def guide(p):
    key = p.stem
    with zipfile.ZipFile(p) as z:
        meta = json.loads(z.read("meta.json"))
        e, t, active = meta["ep"], meta["t"], meta["active"]
        assert set(meta) == {"ep", "t", "plan", "state", "active"}
        assert active in MENU_IDS and due(True, t) and t < 250
        assert meta["plan"] == ag.sha((OUT / "plan.json").read_bytes())
        assert key == f"g{e:02d}-{t}"
        times = sorted({0, t-10, *range(t-4, t+1)})
        assert set(z.namelist()) == {"meta.json"} | {f"{e}-{i}.jpg" for i in times}
        plan = read(OUT / "plan.json")
        items = [
            "你是机器人当前的在线选令教师。主任务是关好立柜最上层抽屉并将黑碗放到柜顶。"
            "请根据实际进展判断是否需要子任务提示，独立选下一段指令。"
            "MAIN 是完整任务，CLOSE 专注关顶屉，PUT 专注把碗放到柜顶。"
            "在三个选项中自由选择，可以保持当前指令、切换子令或随时回到 MAIN。"
            "当前动作进展正常、局部引导已完成或局部引导不合适时可用 MAIN。"
            "需要帮助时请根据未完成目标选择最有用的具体提示。不要依据固定时间或之前选过什么来决定。"
            "与本局初始图对比，检查顶屉左侧突出的盒身是否真的消失，面板是否与下层齐平。"
            "不要把机械臂遮挡当成已关严。黑碗在左边桌面或仅仅被抬起都不算已放在右侧柜顶。"
            "第一张图按横向再纵向给出初帧、上次决策时刻（如与初帧相同则合并）及最近五帧，每格左侧外部、右侧腕部。"
            "第二张图给出初帧和最近五帧的柜子局部。用一句话记录观察到的变化。",
            ag.pack(dict(menu=plan["menu"], goal=plan["plan"],active=active, state=meta["state"])).decode(),
            live.panel(z, e, times, cols=2), make_zoom(z, e, t),
        ]
        x=ag.call("guide", key, items, ag.obj(choice=ag.enum(*MENU_IDS), observation=ag.S))
        assert x["choice"] in MENU_IDS and x["observation"].strip()
        return dict(input=ag.sha(p.read_bytes()), ep=e, t=t, active=active,
                    threads=[live.thread("guide",key)], **x)


def review(p):
    e = int(p.stem[1:])
    with zipfile.ZipFile(p) as z:
        meta = json.loads(z.read("meta.json"))
        assert list(meta) == [str(e)] and set(meta[str(e)]) == {"source", "n"}
        n = meta[str(e)]["n"]
        assert set(z.namelist()) == {"meta.json"} | {
            f"{e}-{i}.jpg" for i in [*range(0, n, 5), n]
        }
    verdict = label.review(p, e, "rl")
    return dict(input=ag.sha(p.read_bytes()), review=verdict)



def decide(path):
    name=path.stem
    dest=OUT / ("answer-"+name+".json")
    if not dest.exists():
        ag.save(dest, (guide if name.startswith("g") else review)(path))
    assert read(dest)["input"] == ag.sha(path.read_bytes())
    return dest
