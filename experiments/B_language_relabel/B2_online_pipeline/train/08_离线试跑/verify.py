"""仅从本地原始回执重新核对每步引导、语言窗口、训练损失与撤教师评测。"""

import gzip, json, math, zipfile
from collections import Counter
from agents import LOG, HERE, MENU, pack, sha, save
from contract import check, validate, schedule, stable
import sparse


def read(name):
    return json.loads((LOG / name).read_bytes())


def digest(name):
    return sha((LOG / name).read_bytes())


def approved(history=False):
    meta = read("old-checked.json" if history else "answer-labels.json")
    check(
        meta["input_sha"] == digest("history.zip" if history else "episodes.zip")
        and meta["plan_sha"] == digest("plan.json"),
        "标注输入错误",
    )
    return {r["id"]: r for r in meta["reviews"]}


def check_history():
    audits = []
    for i, r in approved(True).items():
        k = {12: 342, 9: 542}[i]
        with gzip.open(HERE.parent / "任务1事后重标注-20261224" / f"early-{k}.json.gz") as f:
            db = json.load(f)
        (d,) = [x for x in db if x["init"] == i and x["arm"] == "C"]
        a = validate(d, r, d["sha256"])
        a["windows"] = []
        for e in a["events"]:
            e["train"] = False
            if e["valid"]:
                e["reason"] = "历史复演核验通过，仅归档"
        audits.append(a)
    save(LOG / "历史复核.json", audits)
    return audits


def collection():
    checks = []
    with zipfile.ZipFile(LOG / "records.zip") as z:
        meta = json.loads(z.read("meta.json"))
        check(meta["plan"] == digest("plan.json") and len(meta["cases"]) == 5, "采集配置")
        for i, seed in meta["cases"]:
            a = json.loads(z.read(f"base-{i}.json"))
            d = json.loads(z.read(f"guided-{i}.json"))
            check(
                d["seed"] == seed
                and d["init"] == i
                and 0 <= i < 14
                and a["arm"] == "A"
                and d["arm"] == "C",
                "训练初态异常",
            )
            pair = sparse.check_pair(a, d)
            check(
                not a["decisions"]
                and not a["put_steps"]
                and all(v["prompt"] == MENU["MAIN"] for v in a["rows"]),
                "对照切令",
            )
            cut = d["cut"]
            check(
                [v["t"] for v in d["decisions"]] == list(range(5, cut + 1 if cut else d["step"], 5)),
                "缺少重规划判断",
            )
            for v in d["decisions"]:
                t = v["t"]
                ans = read(f"answer-g{t}.json")
                check(
                    ans["step"] == t
                    and v["input_sha"] == ans["input_sha"] == digest(f"g{t}.zip")
                    and ans["threads"] == v["threads"]
                    and ans["choices"][str(i)] == v["choice"],
                    "在线决策来源不符",
                )
                first = read(f"calls/guide/g{t:03}.json")
                check(v["threads"][0] == first["thread_id"], "缺少 Agent 回执")
                initial = first["output"][f"id{i}"]
                if initial != "MAIN" or t >= 110:
                    final = read(f"calls/guide/g{t:03}_check.json")
                    check(v["threads"][-1] == final["thread_id"], "无二次复判")
                    initial = final["output"][f"id{i}"]
                check(initial == v["choice"] == ("PUT" if t == cut else "MAIN"), "决定不符")
                with zipfile.ZipFile(LOG / f"g{t}.zip") as packfile:
                    obs = json.loads(packfile.read("meta.json"))
                    check(
                        set(obs) == {"step", "ids", "states", "plan_sha", "history"}
                        and set(packfile.namelist())
                        == {"meta.json"} | {f"{j}-{k}.jpg" for j in obs["ids"] for k in range(t - 4, t + 1)}
                        and obs["step"] == t
                        and i in obs["ids"]
                        and len(obs["states"][str(i)]) == 8,
                        "输入包含额外信息",
                    )
            check(
                all(
                    v["prompt"] == MENU["PUT" if cut and cut < v["step"] <= cut + 50 else "MAIN"]
                    for v in d["rows"]
                ),
                "动作执行指令与决策不符",
            )
            checks.append(
                dict(
                    init=i,
                    seed=seed,
                    base=a["success"],
                    guided=d["success"],
                    cut=cut,
                    n=d["step"],
                    put_steps=d["put_steps"],
                    queries=len(d["decisions"]),
                    stable=stable(d["rows"]),
                    pair=pair,
                    stable_at_cut=bool(cut and all(v["closed"] for v in d["rows"][cut - 5 : cut])),
                    closed=d["rows"][-1]["closed"],
                    placed=d["rows"][-1]["placed"],
                )
            )
    save(LOG / "在线复核.json", checks)
    return checks


def check_labels():
    reviews = approved()
    audits = []
    windows = []
    with zipfile.ZipFile(LOG / "records.zip") as z:
        for i, seed in json.loads(z.read("meta.json"))["cases"]:
            d = z.read(f"guided-{i}.json")
            a = validate(json.loads(d), reviews[i], sha(d))
            orig = read(f"calls/relabel/new{i}_evidence.json")
            query = read(f"calls/relabel/new{i}_find.json")
            check(
                orig["output"]["events"] == reviews[i]["events"]
                and reviews[i]["threads"] == [query["thread_id"], orig["thread_id"]],
                "标注来源不符",
            )
            audits.append(a)
            windows.extend(sorted(a["windows"], key=lambda w: w["start"]))
    out = dict(audits=audits, windows=windows)
    save(LOG / "训练候选.json", out)
    return out


def calls():
    ids = set()
    count = Counter()
    usage = Counter()
    elapsed = 0
    for f in sorted((LOG / "calls").glob("*/*.json")):
        a = json.loads(f.read_bytes())
        check(
            a["thread_id"] not in ids
            and a["request"] == sha(pack(a["input"]))
            and a["input"]["backend"] == "codex-exec"
            and a["usage"]["output_tokens"] > 0,
            "无有效推理回执",
        )
        ids.add(a["thread_id"])
        kind = a["stage"] if not a["key"].startswith("old") else "history"
        count[kind] += 1
        usage.update(a["usage"])
        elapsed += a["seconds"]
    check(
        read("plan.json")["plan"] == read("calls/planner/02_confirm.json")["output"]
        and read("plan.json")["generated"] == read("calls/planner/01_split.json")["output"]
        and read("plan.json")["menu"] == MENU,
        "规划复核失败",
    )
    return dict(count=dict(count), usage=dict(usage), inference_seconds=round(elapsed, 3))


def verify():
    hist = check_history()
    live = collection()
    candidates = check_labels()
    windows = candidates["windows"]
    with zipfile.ZipFile(LOG / "verified.zip") as z:

        def take(name):
            return json.loads(z.read(name + ".json"))

        protocol = take("protocol")
        learn = take("update")
        summary = take("summary")
        check(
            protocol["ids"] == schedule(windows) and take("reviewed")["windows"] == windows,
            "学习与采样不匹配",
        )
        check(
            all(sha((HERE / p).read_bytes()) == h for p, h in protocol["sources"].items()),
            "本地云端源码不一致",
        )
        check(
            len(learn["loss"]) == summary["updates"] == 5 and not protocol["teacher_eval"], "训练配置变化"
        )
        for k, loss in enumerate(learn["loss"]):
            check(
                loss["ids"] == protocol["ids"][k]
                and loss["labels"] == [windows[j]["label"] for j in loss["ids"]]
                and math.isclose(
                    loss["actor_loss"],
                    loss["actor_main_loss"] + 0.25 * loss["actor_sub_loss"],
                    rel_tol=1e-4,
                    abs_tol=1e-6,
                )
                and loss["actor_sub_loss"] > 0,
                "子任务损失验证失败",
            )
        check(
            len(learn["before"]) == 20
            and sum(v != learn["after"][k] for k, v in learn["before"].items()) == learn["changed"] > 0,
            "LoRA 无更新",
        )
        for stage in ("initial", "final"):
            check([v["init"] for v in summary[stage]] == list(range(20, 25)), "缺少留出测试")
            for v in summary[stage]:
                d = take(f"{stage}-{v['init']}")
                check(
                    all(v[k] == d[k] for k in ("init", "seed", "start", "success"))
                    and v["seed"] == 812701
                    and not d["decisions"]
                    and not d["put_steps"]
                    and d["cut"] is None
                    and v["steps"] == d["step"] == len(d["rows"])
                    and all(x["prompt"] == MENU["MAIN"] for x in d["rows"] + d["blocks"]),
                    "教师未完全关闭",
                )
                check(
                    all(
                        (x["closed"] and x["placed"]) == (j == d["step"] and d["success"])
                        for j, x in enumerate(d["rows"], 1)
                    )
                    and (d["success"] or d["step"] == 250),
                    "终局计分不一致",
                )
        check(
            [r["start"] for r in summary["initial"]] == [r["start"] for r in summary["final"]],
            "终测初态错配",
        )
        report = dict(
            agents=calls(),
            collection=live,
            updates=learn["loss"],
            changed=learn["changed"],
            lora=learn["lora"],
            initial_weight=protocol["checkpoint"],
            evaluation=summary,
            episodes_used=sorted(set(windows[i]["init"] for pair in protocol["ids"] for i in pair)),
            counts={k: sum(d["success"] for d in summary[k]) for k in ("initial", "final")},
            sampled=len({i for pair in protocol["ids"] for i in pair}),
            artifacts={
                k: digest(k)
                for k in ("plan.json", "episodes.zip", "records.zip", "answer-labels.json", "verified.zip")
            },
        )
        save(LOG / "最终复核.json", report)
        return report


if __name__ == "__main__":
    import sys

    print(dict(old=check_history, live=collection, labels=check_labels, all=verify)[sys.argv[1]]())
