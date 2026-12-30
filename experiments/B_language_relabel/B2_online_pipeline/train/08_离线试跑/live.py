"""只读视觉客户端。每 5 步合并尚未切换的训练局，禁止查看终局、仿真判据或另一分支。"""

import io, json, subprocess, time, zipfile
from PIL import Image, ImageDraw
import deploy
from agents import LOG, auth, call, enum, obj, pack, save, sha


def get(name):
    dest = LOG / name
    if dest.is_file():
        return dest
    for trial in range(4):
        try:
            data = deploy.download(name)
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                assert z.testzip() is None
            dest.write_bytes(data)
            return dest
        except Exception as e:
            print("读取重试", name, type(e).__name__, flush=True)
            if trial == 3:
                raise
            time.sleep(2)


def panel(z, i, times, zoom=False, cols=1):
    w, h = (352, 256) if zoom else (512, 256)
    canvas = Image.new("RGB", (w * cols, (h + 19) * ((len(times) + cols - 1) // cols)))
    draw = ImageDraw.Draw(canvas)
    for pos, t in enumerate(times):
        im = Image.open(io.BytesIO(z.read(f"{i}-{t}.jpg")))
        assert im.size == (512, 256)
        if zoom:
            im = im.crop((124, 65, 256, 161)).resize((w, h))
        x, y = (pos % cols) * w, (pos // cols) * (h + 19)
        draw.text((x + 7, y + 1), f"ID {i}    step {t}", fill="white", font_size=14)
        canvas.paste(im, (x, y + 19))
    buf = io.BytesIO()
    canvas.save(buf, format="JPEG", quality=95, subsampling=0)
    return buf.getvalue()


def thread(stage, k):
    return json.loads((LOG / "calls" / stage / (k + ".json")).read_bytes())["thread_id"]


def compare_frames(z, i, times):
    """以本局第 1 步为参照，保留下层把手、柜体边界和连续五个当前观测。"""
    canvas = Image.new("RGB", (3 * 352, 2 * 342))
    draw = ImageDraw.Draw(canvas)
    with zipfile.ZipFile(LOG / "g5.zip") as ref:
        for k, t in enumerate([1, *times]):
            raw = (ref if not k else z).read(f"{i}-{t}.jpg")
            im = Image.open(io.BytesIO(raw)).crop((102, 70, 256, 210)).resize((352, 320))
            x, y = (k % 3) * 352, (k // 3) * 342
            draw.text((x + 5, y), f"ID {i}   step {t}", fill="white", font_size=16)
            canvas.paste(im, (x, y + 22))
    buf = io.BytesIO()
    canvas.save(buf, format="JPEG", quality=96)
    return buf.getvalue()


def guide(z, meta):
    plan = json.loads((LOG / "plan.json").read_bytes())
    assert meta["plan_sha"] == sha((LOG / "plan.json").read_bytes())
    t = meta["step"]
    ids = meta["ids"]
    times = list(range(t - 4, t + 1))
    task = (
        "你是多环境并行的机械臂在线教师，每个 ID 的物理状态独立，每局目前只执行过完整主令。"
        "任务和阶段为 "
        + pack(dict(menu=plan["menu"], plan=plan["plan"])).decode()
        + "。各图每行一帧，从上到下最近连续五步，左侧外部、右侧腕部。"
        "左图右侧的深色小立柜顶层抽屉向左拉开，完全关闭时顶层抽屉面板与下层对齐，剩下突出的金属把手正常。"
        "仅当五帧均明确关到底才转入 PUT。明显尚开选 MAIN。可能关严或看不清可请求一次 inspect_drawer 局部放大后决定。"
        "当前步数仅标识时序，不可据此猜测。输出每个 ID 的判断。"
    )
    initial = [task, "已执行步数与当前机械臂本体状态 " + pack(dict(t=t, states=meta["states"])).decode()]
    compare = t >= 110
    if compare:
        initial.append(
            "每个 ID 还附一张 compare_frames 对照图。左上是本局开始时顶屉拉出的参考，另外五格是当前窗口。先比较顶层木盒向左的突出量是否消失。斜俯视下，关闭时三层把手大致成一条斜线。"
        )
    for i in ids:
        initial.extend([f"ID {i}", panel(z, i, times)])
        if compare:
            initial.append(compare_frames(z, i, times))
    k = f"g{t:03d}"
    decision = call(
        "guide", k, initial, obj(**{"id" + str(i): enum("MAIN", "inspect_drawer", "PUT") for i in ids})
    )
    threads = [thread("guide", k)]
    checks = [i for i in ids if compare or decision["id" + str(i)] != "MAIN"]
    if checks:
        items = [
            task,
            "对这些接近切换的场景，工具 inspect_drawer 回传同五帧外部视角局部放大图。仍未推齐或证据不充分时保留 MAIN。",
        ]
        if compare:
            items.append(
                "工具返回每个 ID 的外部相机 2×3 对照图，左上是本局开始时的参照，勿计入五帧。其余五格为当前五帧。参照图中向左伸出一整段的深色盒子是拉出的抽屉。若它已缩回且三个金属把手沿柜体边缘对齐，说明抽屉关闭，选 PUT。主令 MAIN 用于仍有明显突出或无法辨别。"
            )
        for i in checks:
            items.extend([f"ID {i}", compare_frames(z, i, times) if compare else panel(z, i, times, True)])
        verdict = call(
            "guide", k + "_check", items, obj(**{"id" + str(i): enum("MAIN", "PUT") for i in checks})
        )
        threads.append(thread("guide", k + "_check"))
        decision.update(verdict)
    return {str(i): decision["id" + str(i)] for i in ids}, threads


def wait(t):
    v = deploy.remote(f"""os.chdir(w)
for _ in range(100):
 if Path("episodes.zip").exists():print('STATE done');break
 if Path("g{t}.zip").exists():print('STATE ready');break
 if Path("worker.log").exists() and 'Traceback (most recent call last)' in Path("worker.log").read_text()[-1200:]:print('STATE error');break
 time.sleep(.5)
else:print('STATE wait')""")
    return next(x[6:] for x in v.splitlines() if x.startswith("STATE "))


def live():
    for t in range(5, 250, 5):
        dest = LOG / f"answer-g{t}.json"
        if dest.exists() and (LOG / f"g{t + 5}.zip").exists():
            assert sha((LOG / f"g{t}.zip").read_bytes()) == json.loads(dest.read_bytes())["input_sha"]
            continue
        while True:
            try:
                state = wait(t)
            except (RuntimeError, subprocess.TimeoutExpired):
                time.sleep(2)
                state = wait(t)
            if state != "wait":
                break
        if state == "done":
            break
        if state == "error":
            deploy.status()
            raise RuntimeError("云端仿真中断")
        p = get(f"g{t}.zip")
        with zipfile.ZipFile(p) as z:
            meta = json.loads(z.read("meta.json"))
            assert meta["step"] == t and all(0 <= i < 14 for i in meta["ids"])
            choices, threads = guide(z, meta)
        save(dest, dict(input_sha=sha(p.read_bytes()), step=t, choices=choices, threads=threads))
        deploy.upload(dest)
        if all(c == "PUT" for c in choices.values()):
            break
    while True:
        state = wait(250)
        if state == "done":
            break
        if state == "error":
            raise RuntimeError("仿真异常")
    get("episodes.zip")
    get("records.zip")
    print("采集结束")


if __name__ == "__main__":
    auth()
    live()
