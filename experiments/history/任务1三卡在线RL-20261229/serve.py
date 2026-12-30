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


def guide(p):
    key = p.stem
    with zipfile.ZipFile(p) as z:
        meta = json.loads(z.read("meta.json"))
        e, t = meta["ep"], meta["t"]
        assert (
            set(meta) == {"ep", "t", "plan", "state", "active"}
            and meta["active"] == "MAIN"
        )
        assert (
            meta["plan"] == ag.sha((OUT / "plan.json").read_bytes())
            and p.name == f"g{e:02d}-{t}.zip"
        )
        times = list(range(t - 4, t + 1))
        assert set(z.namelist()) == {"meta.json"} | {
            f"{e}-{i}.jpg" for i in [0, *times]
        }
        plan = read(OUT / "plan.json")
        items = [
            "你是机械臂的在线选令教师。当前处于主命令 MAIN。读取当前状态、过去和当前连续五帧的双视角图，选择下一阶段。菜单及目标 "
            + ag.pack(dict(menu=plan["menu"], plan=plan["plan"])).decode(),
            "顶层抽屉初始向左突出，抽屉盒完全推入小立柜、面板与下面对齐且只有金属把手突出时，顶屉关好。连续五帧均已关严选 PUT，接下来短时提示把黑碗放到柜顶。没关严继续 MAIN。需要放大复查时请求 inspect_drawer。不要根据时间猜测。图一左外部右腕部。图二左上为初始参照，其他五格为当前窗口。",
            "当前步数与机械臂状态 "
            + ag.pack(dict(step=t, state=meta["state"])).decode(),
            live.panel(z, e, times),
            make_zoom(z, e, t),
        ]
        x = ag.call(
            "guide",
            key,
            items,
            ag.obj(choice=ag.enum("MAIN", "PUT", "inspect_drawer"), observation=ag.S),
        )
        threads = [live.thread("guide", key)]
        if x["choice"] == "inspect_drawer":
            x = ag.call(
                "guide",
                key + "_zoom",
                items
                + [
                    "工具返回相同五帧的局部放大图。请给出决定，仍不确定时保留 MAIN。",
                    live.panel(z, e, times, True),
                ],
                ag.obj(choice=ag.enum("MAIN", "PUT"), observation=ag.S),
            )
            threads.append(live.thread("guide", key + "_zoom"))
        return dict(input=ag.sha(p.read_bytes()), ep=e, t=t, threads=threads, **x)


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


def serve(name):
    for retry in range(7):
        try:
            path = get(name)
            ans = OUT / ("answer-" + path.stem + ".json")
            if not ans.exists():
                ag.save(ans, (guide if name.startswith("g") else review)(path))
            assert read(ans)["input"] == ag.sha(path.read_bytes())
            upload(ans)
            return
        except Exception as exc:
            print("重试", name, retry, type(exc).__name__, flush=True)
            if retry == 6:
                raise
            time.sleep(min(60, 7 * 2**retry))


def pending(busy):
    script = (
        """os.chdir(w)
skip=set("""
        + repr(list(busy))
        + """)
def status():
 if Path('done.json').exists():return ['done']
 logs=sorted(w.glob('run*.log'),key=lambda p:p.stat().st_mtime)
 if logs and 'Traceback (most recent call last)' in logs[-1].read_text(errors='replace')[-2300:]:return ['error']
 return [p.name for pattern in ('g*.zip','r[0-9][0-9].zip') for p in sorted(w.glob(pattern)) if p.name not in skip and not (w/('answer-'+p.stem+'.json')).exists()]
for _ in range(24):
 l=status()
 if l:break
 time.sleep(.5)
print('RUNRESULT '+json.dumps(l))"""
    )
    return json.loads(
        next(
            s[10:] for s in dp.remote(script).splitlines() if s.startswith("RUNRESULT ")
        )
    )


def run():
    started = time.time()
    with ThreadPoolExecutor(max_workers=1) as tp:
        jobs = {}
        while time.time() - started < 4500:
            for k, f in list(jobs.items()):
                if f.done():
                    f.result()
                    del jobs[k]
            try:
                ns = pending(jobs)
            except Exception as ex:
                print("轮询重试", type(ex).__name__, flush=True)
                time.sleep(4)
                continue
            if ns == ["done"]:
                print("撤教师终测已完成", flush=True)
                get("verified.zip")
                get("done.json")
                return
            if ns == ["error"]:
                raise RuntimeError("云端运行异常，检查日志")
            for n in ns:
                print("处理", n, flush=True)
                jobs[n] = tp.submit(serve, n)
    raise TimeoutError("超出等待时间")


if __name__ == "__main__":
    run()
