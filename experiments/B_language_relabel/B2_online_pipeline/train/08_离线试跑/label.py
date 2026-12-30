"""局后视觉复核。仅使用菜单及全程图像，隐藏在线选令、仿真真值和结果。"""

from live import panel, thread, get
import concurrent.futures, io, json, sys, zipfile
from PIL import Image
from agents import I, LOG, S, auth, call, enum, obj, pack, save, sha


def review(path, i, prefix):
    with zipfile.ZipFile(path) as z:
        plan = json.loads((LOG / "plan.json").read_bytes())
        meta = json.loads(z.read("meta.json"))[str(i)]
        n = meta["n"]
        seq = list(range(0, n, 5)) + [n]
        stamps = sorted(set(seq[::4] + seq[-2:]))
        key = prefix + str(i)
        task = (
            "你是机器人事后轨迹标注员。仅依据同一局影像复盘实际完成的动作。"
            "每格左为固定相机、右为腕部相机。顺序先横向再换行，step 表示已经执行的控制步。"
            "左视角右侧深色柜子顶屉向左拉开，关严后只有金属把手突出。碗的外部深色、内部白色有纹理。"
            "放碗要求碗已到柜顶上，机械爪无需松开；仅在桌面碰碗或抬起不算上柜。"
            "子任务与目标为 " + pack(dict(menu=plan["menu"], plan=plan["plan"])).decode()
        )
        overview = panel(z, i, stamps, False, 3)
        first = call(
            "relabel",
            key + "_find",
            [
                task,
                "调用 inspect_interval 工具，在两个阶段分别选择要细看的时间中心。疑似失败也需核查。"
                + "可选帧 "
                + str(stamps),
                overview,
            ],
            obj(action=enum("inspect_interval"), drawer_focus=I, bowl_focus=I),
        )
        focus = [min(seq, key=lambda x: abs(x - first[k])) for k in ("drawer_focus", "bowl_focus")]
        clips = [
            sorted({t for t in seq if abs(t - f) <= 15} | ({n} if k else set()))
            for k, f in enumerate(focus)
        ]
        # 分开核查物体与柜顶，避免将腕部画面里的碗误当成已经上柜。
        early = [t for t in seq if t <= min(120, n) and t % 10 == 0]
        final_steps = sorted({0, n, *seq[-5:]})

        def outside(times):
            canvas = Image.new("RGB", (2 * 384, ((len(times) + 1) // 2) * 346))
            from PIL import ImageDraw

            labels = ImageDraw.Draw(canvas)
            for j, t in enumerate(times):
                im = (
                    Image.open(io.BytesIO(z.read(f"{i}-{t}.jpg")))
                    .crop((40, 30, 256, 215))
                    .resize((384, 324))
                )
                x, y = (j % 2) * 384, (j // 2) * 346
                labels.text((x + 6, y + 1), f"step {t}", fill="white", font_size=16)
                canvas.paste(im, (x, y + 22))
            out = io.BytesIO()
            canvas.save(out, format="JPEG", quality=96)
            return out.getvalue()

        items = [
            task,
            "以下五张图按次序为全程双视角预览、inspect_interval 返回的抽屉细节与碗的双视角、"
            "阶段一外部视角时序对比、首帧与最后数帧的外部视角对比。对比图只含外部相机。",
            overview,
            panel(z, i, clips[0], True, 3),
            panel(z, i, clips[1], False, 2),
            outside(early),
            outside(final_steps),
            "按实际行为列出确定完成的子任务，省略失败尝试。每项标出连续有效动作的起始观测步 start，"
            "以及能确认该目标已经完成的证据观测步 evidence。选用所给图像步号，相隔至少10步。"
            "对 CLOSE 回看抽屉明显突出且机械臂正在接近的时刻作为 start，不能从已经关好的静止画面开始。"
            "对 PUT 以外部相机为准。碗若仍在外部画面左侧浅色桌面，或仅腕部看得到碗，不能标 PUT。"
            "需确认碗从左侧移到了右侧深色柜顶，成功持续到最后时取最后帧为证据。"
            "用一句可见事实说明对象位置。候选帧 "
            + str(sorted(set(stamps + clips[0] + clips[1] + early + final_steps))),
        ]
        event = obj(label=enum("CLOSE", "PUT"), start=I, evidence=I, observation=S)
        final = call(
            "relabel",
            key + "_evidence",
            items,
            obj(action=enum("submit"), events=dict(type="array", items=event)),
        )
        allowed = set(stamps + clips[0] + clips[1] + early + final_steps)
        result = dict(
            id=i,
            source=meta["source"],
            n=n,
            events=final["events"],
            visible=sorted(allowed),
            tool=first,
            threads=[thread("relabel", key + s) for s in ("_find", "_evidence")],
        )
        save(LOG / (key + "-evidence.json"), result)
        return result


def run(historical):
    path = get("history.zip" if historical else "episodes.zip")
    with zipfile.ZipFile(path) as z:
        ids = list(map(int, json.loads(z.read("meta.json"))))
    assert sorted(ids) == ([9, 12] if historical else [5, 6, 8, 9, 12])
    prefix = "old" if historical else "new"
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        results = list(pool.map(lambda i: review(path, i, prefix), ids))
    save(
        LOG / ("old-checked.json" if historical else "answer-labels.json"),
        dict(
            input_sha=sha(path.read_bytes()),
            plan_sha=sha((LOG / "plan.json").read_bytes()),
            reviews=results,
        ),
    )


if __name__ == "__main__":
    auth()
    run(sys.argv[1] == "old")
