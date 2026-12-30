"""按原切点核查数据来源。新的复判记录不参与旧数据筛选。"""

import csv
import json
import struct
from collections import Counter
from hashlib import sha256
from pathlib import Path

here = Path(__file__).resolve().parent
raw = here.parents[3] / "raw/data"
new = raw / "RSI停滞现场2026-12-20"
root = raw / "RSI在线引导2026-12-19/零API"
sft = raw / "RSI长程基座2026-12-12/任务1/混合SFT"


def read(path):
    return json.loads(path.read_bytes())


def run():
    table = read(new / "原件校验.json")["sha256"]
    lock = read(root / "锁定快照.json")
    keys = read(root / "待人工核验.json")["candidates"]
    old = read(root / "人工核验.json")["judgments"]
    notes = read(here / "现场解读.json")
    assert len(keys) == len(set(keys)) == 67 and len(table) == 134
    assert set(notes) == set(old) and len(notes) == 24
    assert {k for k, v in old.items() if v["通过"]} == set(lock["selected"])
    assert all(
        table[k + "." + ext] == v
        for k, items in lock["snapshot_sha256"].items()
        for ext, v in items.items()
    )
    scenes = {}
    listing = []
    for key in keys:
        for ext in ("json", "png"):
            name = key + "." + ext
            body = (new / "原现场" / name).read_bytes()
            assert sha256(body).hexdigest() == table[name]
            if ext == "png":
                assert body[:8] == b"\x89PNG\r\n\x1a\n" and struct.unpack(
                    ">II", body[16:24]
                ) == (512, 1280)
        scene = read(new / "原现场" / (key + ".json"))
        scenes[key] = scene
        i, seed, cut = map(int, key.split("-"))
        assert (scene["init_id"], scene["policy_seed"], scene["step"]) == (i, seed, cut)
        assert len(scene["actions"]) == cut
        assert (
            sha256(
                b"".join(struct.pack("<7f", *a) for a in scene["actions"])
            ).hexdigest()
            == scene["prefix_sha256"]
        )
        obs = scene["observations"]
        assert [o["step"] for o in obs] == list(range(cut - 20, cut + 1))
        d = [s["distance"] * 100 for s in obs]
        assert all(s["closed"] and not s["placed"] for s in obs)
        assert d[0] - min(d) < 2
        label = old.get(key, {}).get("原因", "无批注")
        listing.append(
            [
                key,
                label,
                *[round(x, 3) for x in d[::5]],
                round(d[-6] - d[-1], 3),
                round(d[-11] - d[-1], 3),
                round(d[0] - min(d), 3),
                ",".join(str(s["step"]) for s in obs if s["contact"]),
                notes.get(key, ""),
            ]
        )
    with (here / "切点前证据.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "编号",
                "旧批注",
                "前20步距离cm",
                "前15步距离cm",
                "前10步距离cm",
                "前5步距离cm",
                "当前距离cm",
                "最后5步缩短cm",
                "最后10步缩短cm",
                "相对窗口起点最大缩短cm",
                "窗口内碰碗步",
                "本轮复核意见",
            ]
        )
        w.writerows(listing)
    conf = read(sft / "核验.json")
    weight = read(new / "权重只读核验.json")
    runinfo = read(root / "运行核验.json")
    assert weight["weights"] == runinfo["weights"] == conf["重建检查点SHA256"]
    assert conf["原始张量逐项一致"] == 71
    trials = read(sft / "逐局终测.json")["tasks"]["libero90_task_1"]["trials"]
    assert all(t["command"] == runinfo["main"] for t in trials)
    by_id = {t["init_id"]: t for t in trials}
    assert set(by_id) == set(range(20, 50))
    scan = read(root / "主令筛查.json")
    assert len(scan) == 30
    pairs = []
    for key in lock["selected"]:
        pair = read(root / "分支结果" / (key + ".json"))
        snap = pair["snapshot"]
        assert snap == scenes[key]
        i, t = snap["init_id"], snap["step"]
        a, b = pair["A"], pair["B"]
        assert (
            pair["weights"] == weight["weights"]
            and pair["teacher_calls"] == pair["updates"] == 0
        )
        assert all(row["prompt"] == runinfo["main"] for row in a["trajectory"])
        assert all(
            row["prompt"] == runinfo["subgoal" if row["step"] <= t + 50 else "main"]
            for row in b["trajectory"]
        )
        assert a["keys"][0] == b["keys"][0] == snap["key"]
        prior = by_id[i]
        later = [s for s in scenes.values() if s["init_id"] == i and s["step"] > t]
        row = {
            "编号": key,
            "旧终测成功": prior["success"],
            "旧终测步": prior["steps"],
            "分支A成功": a["success"],
            "分支A步": a["step"],
            "分支B成功": b["success"],
            "分支B步": b["step"],
        }
        if later:
            last = max(later, key=lambda s: s["step"])
            assert last["actions"][:t] == snap["actions"]
            err = max(
                abs(x - y)
                for x, y in zip(last["actions"][t], a["trajectory"][0]["action"])
            )
            row.update(
                {
                    "同次筛查末切点": last["step"],
                    "第一步动作最大绝对差": err,
                    "末切点物理观测指纹相同": last["fingerprint"]
                    == a["trajectory"][last["step"] - t - 1]["state"],
                }
            )
        pairs.append(row)
    same = [r for r in pairs if r["旧终测成功"] == r["分支A成功"]]
    comparable = [r for r in pairs if "同次筛查末切点" in r]
    stats = {
        "当前权重与两份历史摘要一致": weight["weights"],
        "旧终测总步": sum(t["steps"] for t in trials),
        "旧终测成功": sum(t["success"] for t in trials),
        "主令筛查总步": sum(x["step"] for x in scan),
        "主令筛查结束原因": dict(Counter(s["reason"] for s in scan)),
        "旧终测同批14例成功": sum(r["旧终测成功"] for r in pairs),
        "分支A成功": sum(r["分支A成功"] for r in pairs),
        "分支B成功": sum(r["分支B成功"] for r in pairs),
        "旧终测和分支A成败相同": len(same),
        "成败相反": [r["编号"] for r in pairs if r not in same],
        "终止步相同": [r["编号"] for r in pairs if r["旧终测步"] == r["分支A步"]],
        "可比筛查前缀": len(comparable),
        "首步动作有差异": sum(r["第一步动作最大绝对差"] > 0 for r in comparable),
        "后续指纹相同": sum(r["末切点物理观测指纹相同"] for r in comparable),
        "24条中窗口起距不足2cm": [r[0] for r in listing if r[0] in old and r[2] < 2],
        "旧终测与分支A比较说明": "按初态对齐。筛查与分支A逐步比较仅使用同次筛查存在更晚切点的现场，首步差为七维动作中最大绝对分量差，不能由此确定偏差来源。",
    }
    print(json.dumps(stats, ensure_ascii=False))
    (here / "A组复用审计.json").write_text(
        json.dumps({"汇总": stats, "逐对": pairs}, ensure_ascii=False, indent=2)
    )


if __name__ == "__main__":
    run()
