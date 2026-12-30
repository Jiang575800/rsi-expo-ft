"""根据归档的观测重新拼出每一次正式视觉请求，离线核实请求摘要与决策。"""

import json, zipfile
from collections import Counter
import agents, live, label
from agents import LOG, save
from contract import check
from verify import read, digest


def check_samples():
    """对照原始逐步记录，核对训练实际读取的缓存和每个动作。"""
    import numpy as np

    with zipfile.ZipFile(LOG / "verified.zip") as z:
        protocol = json.loads(z.read("protocol.json"))
        windows = json.loads(z.read("reviewed.json"))["windows"]
    check(protocol["cache"] == digest("samples.npz"), "训练缓存摘要不同")
    check(windows == read("训练候选.json")["windows"], "动作窗清单不同")
    n = len(windows)
    seen = set()
    with (
        np.load(LOG / "samples.npz", allow_pickle=False) as cache,
        zipfile.ZipFile(LOG / "records.zip") as records,
    ):
        for key, dims in (
            ("image", (256, 256, 3)),
            ("wrist_image", (256, 256, 3)),
            ("state", (8,)),
            ("actions", (10, 7)),
        ):
            data = cache[key]
            check(data.shape == (n, *dims) and np.isfinite(data).all(), "缓存内容异常")
        actions = cache["actions"]
        for idx, w in enumerate(windows):
            case = w["init"]
            trajectory = json.loads(records.read(f"guided-{case}.json"))
            block = trajectory["rows"][w["first"] - 1 : w["last"]]
            steps = {(case, row["step"]) for row in block}
            check(len(steps) == 10 and steps.isdisjoint(seen), "同一次动作被重复切窗")
            seen.update(steps)
            check(
                np.array_equal(
                    actions[idx],
                    np.asarray([row["action"] for row in block], np.float32),
                ),
                "监督动作改变",
            )
    ids = [k for batch in protocol["ids"] for k in batch]
    result = dict(
        cache=protocol["cache"],
        windows=n,
        matched_actions=len(seen),
        uses=len(ids),
        sampled=sorted(set(ids)),
    )
    save(LOG / "训练缓存复核.json", result)
    print(result)


def run(full=True):
    counts = Counter()
    original = agents.call

    def cached(stage, key, items, schema):
        path = LOG / "calls" / stage / (key + ".json")
        check(path.is_file(), "缺少推理回执")
        counts[stage] += 1
        return original(stage, key, items, schema)

    old = (agents.call, live.call, label.call)
    agents.call = live.call = label.call = cached
    try:
        check(agents.plan() == read("plan.json"), "子命令不同")
        for t in range(5, 111, 5):
            with zipfile.ZipFile(LOG / f"g{t}.zip") as z:
                choices, threads = live.guide(z, json.loads(z.read("meta.json")))
            ans = read(f"answer-g{t}.json")
            check(
                choices == ans["choices"] and threads == ans["threads"],
                "在线请求无法复核",
            )
        if full:
            for r in read("answer-labels.json")["reviews"]:
                check(
                    label.review(LOG / "episodes.zip", r["id"], "new") == r,
                    "事后请求无法复核",
                )
            save(
                LOG / "正式调用复核.json",
                dict(verified=dict(counts), compare_start=110, first_frame=1),
            )
        print(dict(counts))
    finally:
        agents.call, live.call, label.call = old


if __name__ == "__main__":
    run()
    check_samples()
