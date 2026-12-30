"""固定池六臂锁定 260 步的独立重载复核。新布局、受扰和原进程对照始终分开。"""

import argparse
import random
import statistics
import time
from contextlib import closing
from pathlib import Path

import qcheck_eval as check
import qstress as s
from qstress import create, digest, read, require, sha

ROOT = s.ROOT
OUT = s.STRESS / "终验"
LOCK = s.STRESS / "终验锁.json"
TARGETS = {142: 520, 242: 260}
ARMS = ("B", "L", "R")
STEP = 260
SECTIONS = ("官方", "未剪枝", *s.CONDITIONS)
README = "主实验未过门。固定池260步的重载诊断不与原训练进程结果拼接。新布局、未剪枝扩展、受扰与校准单列，禁止用其调参或重开主实验晋级。"


def targets():
    """冻结原实验中两个种子三臂的指定检查点，拒绝改用后来的追加组。"""
    folders = {}
    for seed, end in TARGETS.items():
        exposure = set()
        for arm in ARMS:
            name = f"100_{arm}_{seed}_{end}"
            folder = ROOT / "runs" / name
            receipt = ROOT / "receipts" / f"{name}.ok.json"
            meta = folder / "checkpoints/260/_CHECKPOINT_METADATA"
            rec = read(receipt)
            pre = read(folder / "预检.json")
            endrec = read(folder / "完成.json")
            diagnostic = read(folder / "诊断-260.json")
            evidence = read(folder / "评估-260.json")
            require(
                rec["ok"]
                and rec["name"]
                == rec["key"]
                == name
                == pre["组"]
                == endrec["组"]
                == evidence["组"]
                and rec["sha"]
                == pre["代码散列"]["qtrain.py"]
                == sha(ROOT / "qtrain.py")
                and pre["清单散列"] == rec["plan"] == s.PLAN
                and pre["归一化散列"] == s.NORM
                and pre["训练种子"]
                == seed
                == evidence["训练种子"]
                == rec["spec"]["seed"]
                and pre["屏蔽"]["屏蔽组"] == arm == rec["spec"]["arm"]
                and endrec["更新"] == end == rec["spec"]["end"]
                and evidence["更新"] == STEP
                and [x["初态"] for x in evidence["逐局"]] == list(range(20, 50))
                and diagnostic["LoRA散列"] == endrec["LoRA散列"]["260"]
                and read(meta)["commit_timestamp_nsecs"] > 0,
                "检查点与原始回执不一致 " + name,
            )
            exposure.add(
                (
                    pre["行号摘要"],
                    pre["训练在线动作散列"],
                    pre["初始演员散列"],
                    pre["归一化散列"],
                )
            )
            folders[f"{seed}_{arm}"] = {
                "原组": name,
                "原回执": sha(receipt),
                "元数据": sha(meta),
                "原评估": sha(folder / "评估-260.json"),
                "LoRA": diagnostic["LoRA散列"],
                "种子": seed,
                "臂": arm,
            }
        require(len(exposure) == 1, "固定池回放或起点未配平")
    return folders


def spec(pack):
    candidates = pack["候选"]
    require([c["初态"] for c in candidates] == s.FRESH + s.EXTRA, "候选集变化")
    for c in candidates:
        require(
            c["层"] == ("官方" if c["初态"] in s.FRESH else "未剪枝")
            and (not c["有效"] or len(c["复位"]) == 2 and len(set(c["复位"])) == 1),
            "布局复位异常",
        )
    return {
        "检查点": targets(),
        "更新": STEP,
        "上限": 200,
        "策略": "基础VLA",
        "说明": README,
        "准备散列": sha(s.STRESS / "准备.json"),
        "快照散列": pack["快照散列"],
        "布局": candidates,
        "归一化": s.NORM,
        "重载校准": check.IDS,
        "布局噪声": "20261218折入42及布局编号。各训练种子复用相同布局与噪声。",
        "受扰噪声": "20261218折入训练种子与布局编号。每种子内两条件和各臂配对，种子间不同。",
        "复核": "仅142、242的重载补充诊断，不改变受扰原进程内542、642注册。受扰相对同一对照少3/12或差中差少3/12在两种子均出现才提示退化。任一种子受扰全臂零成功视作地板效应。",
        "代码": {
            p.name: sha(p)
            for p in (Path(__file__), Path(check.__file__), Path(s.__file__))
        },
    }


def locked():
    pack = s.prepared()
    require(digest(spec(pack)) == sha(LOCK), "终验锁不匹配或输入已变化")
    return pack, read(LOCK)


def rollout(agent, task, out, info, pack, started):
    states = s.locked_states()
    model = agent.cache_infer_params()
    rows = []

    def log(row):
        rows.append(row)
        create(out / f"第{len(rows):02d}局.json", row)
        print(
            info["原组"],
            row["层"],
            row["初态"],
            row["步"],
            row["成功"],
            "累计秒",
            round(time.monotonic() - started, 1),
            flush=True,
        )

    for c in pack["候选"]:
        if not c["有效"]:
            continue
        with closing(s.new_env(task.config)) as env:
            obs, fp = s.reset_fresh(env, c["初态"], states)
            require(fp == c["复位"][0], "与预注册可行性快照不同")
            row = s.play(model, env, obs, 42, c["初态"], total=0)
            log({**row, "层": c["层"], "快照": fp})
    fresh_sec = time.monotonic()
    for c in pack["快照"]:
        with closing(s.new_env(task.config)) as env:
            obs, snap = s.replay(env, c)
            require(all(c[k] == v for k, v in snap.items()), "与预注册受扰快照不同")
            row = s.play(model, env, obs, info["种子"], c["初态"])
            log({**row, "层": c["条件"], "快照": snap["快照"]})
    del model
    stress_sec = time.monotonic()
    # 原训练进程与重载进程按完全相同的评估设置重新比较。原模型未保存首块，只比较共同字段。
    original = read(ROOT / "runs" / info["原组"] / "评估-260.json")["逐局"][:10]
    calibration = check.evaluate(agent, task)
    diff = check.compare(original, calibration)
    require(
        [x["初态"] for x in original] == check.IDS == [x["初态"] for x in calibration],
        "校准布局变化",
    )
    return {
        "来源": info,
        "锁": sha(LOCK),
        "逐局": rows,
        "重载校准": diff,
        "校准逐局": calibration,
        "成功分层": counts(rows),
        "启动及额外布局秒": fresh_sec - started,
        "受扰秒": stress_sec - fresh_sec,
        "校准秒": time.monotonic() - stress_sec,
        "总秒": time.monotonic() - started,
        "说明": README,
    }


def evaluate(seed, arm):
    started = time.monotonic()
    pack, lock = locked()
    key = f"{seed}_{arm}"
    info = lock["检查点"][key]
    ckpts = ROOT / "runs" / info["原组"] / "checkpoints"
    out = OUT / key
    if (out / "结果.json").exists():
        require(read(out / "结果.json")["锁"] == sha(LOCK), "已有结果未通过锁校验")
        print("已完成，不重复评估", key)
        return
    entry = check.prepare(out, resume=True)
    import orbax.checkpoint as ocp
    from expo_ft import libero_driver

    handlers = {k: ocp.PyTreeCheckpointHandler() for k in ("agent", "params")}
    options = ocp.CheckpointManagerOptions(
        read_only=True, create=False, enable_async_checkpointing=False
    )

    class Pinned:
        def all_steps(self):
            return (STEP,)

        def restore(self, requested, **kwargs):
            require(requested in (None, STEP), "非指定检查点")
            return manager.restore(STEP, **kwargs)

    def driver(
        flags, tasks, agent, processor, pinned, save_checkpoint, log_dir, start_step
    ):
        require(
            flags.libero_eval_only
            and flags.resume
            and not flags.overwrite
            and not flags.decision_enabled
            and not flags.hindsight_enabled,
            "只读配置异常",
        )
        require(
            len(tasks) == 1
            and tasks[0].id == s.TASK
            and flags.seed == 42
            and flags.replan_steps == 5
            and agent.N == 8
            and start_step == int(agent.actor_train_state.step) == STEP
            and tasks[0].config.eval_max_episode_steps == 200,
            "评估设置异常",
        )
        require(
            all(
                int(x.step) == 0
                for x in (
                    agent.critic,
                    agent.filter_critic,
                    agent.edit_actor,
                    agent.temp,
                )
            ),
            "非固定池模型",
        )
        cfg = flags.config
        lora = check.fingerprint(
            agent.actor_train_state.params.filter(
                agent.actor.train_config.trainable_filter
            )
        )
        norm = sha(Path(cfg.pi05_assets_dir) / cfg.pi05_asset_id / "norm_stats.json")
        require(lora == info["LoRA"] and norm == s.NORM, "恢复的LoRA或归一化参数损坏")
        create(
            out / "恢复.json",
            {"LoRA": lora, "归一化": norm, "锁": sha(LOCK), "来源": info},
        )
        result = rollout(agent, tasks[0], out, info, pack, started)
        create(out / "结果.json", result)
        print(
            key,
            result["成功分层"],
            "重载差异",
            result["重载校准"],
            "总秒",
            result["总秒"],
            flush=True,
        )

    with ocp.CheckpointManager(
        str(ckpts), item_handlers=handlers, options=options
    ) as manager:
        require(STEP in manager.all_steps(), "260检查点不可用")
        entry.initialize_checkpoint_dir = lambda *a, **kw: (Pinned(), True)
        libero_driver.run_training = driver
        entry.app.run(entry.main)


def counts(rows):
    out = {}
    for tag in SECTIONS:
        part = [r for r in rows if r["层"] == tag]
        out[tag] = {
            "局数": len(part),
            "成功": sum(r["成功"] for r in part),
            "未入屉": sum(r["入屉"] is None for r in part),
            "入屉后未完成": sum(r["入屉"] is not None and not r["成功"] for r in part),
            "超时": sum(r["超时"] for r in part),
        }
    return out


def validate(rows, pack, seed, common):
    order = [(c["初态"], c["层"], c["复位"][0]) for c in pack["候选"] if c["有效"]]
    order.extend((c["初态"], c["条件"], c["快照"]) for c in pack["快照"])
    require(
        [(r["初态"], r["层"], r["快照"]) for r in rows] == order, "逐局布局或快照有误"
    )
    for r in rows:
        i = r["初态"]
        stress = r["层"] in s.CONDITIONS
        n = r["步"] - (15 if stress else 0)
        require(
            type(r["成功"]) is bool
            and n > 0
            and r["步"] <= 200
            and (r["成功"] or r["步"] == 200)
            and r["超时"] != r["成功"],
            "终止信息错误",
        )
        keys = r["逐块随机键"]
        require(len(keys) == (n + 4) // 5 and keys[0] == r["首键"], "随机数记录缺失")
        marker = (seed if stress else 42, i)
        previous = common.setdefault(marker, keys)
        m = min(len(previous), len(keys))
        require(keys[:m] == previous[:m], "同一布局的噪声不配对")
        if len(keys) > m:
            common[marker] = keys


def pairs(left, right):
    require(set(left) == set(right), "配对初态不同")
    shared = [
        i for i in left if left[i]["入屉"] is not None and right[i]["入屉"] is not None
    ]
    delta = {i: int(left[i]["成功"]) - int(right[i]["成功"]) for i in left}
    return {
        "独胜": [i for i, x in delta.items() if x == 1],
        "独负": [i for i, x in delta.items() if x == -1],
        "差": sum(delta.values()),
        "共同入屉": len(shared),
        "首次入屉配对差中位数": statistics.median(
            left[i]["入屉"] - right[i]["入屉"] for i in shared
        )
        if shared
        else None,
        "逐布局差": delta,
    }


def cluster(delta):
    """按布局而非布局×种子等权抽样，比例差区间用于描述。"""
    if not delta:
        return {"布局": 0, "差": None, "区间": None}
    rng = random.Random(20261218)
    x = [statistics.mean(v) for v in delta.values()]
    sim = sorted(sum(rng.choices(x, k=len(x))) / len(x) for _ in range(5000))
    return {"布局": len(x), "差": statistics.mean(x), "区间": [sim[124], sim[4874]]}


def analyze(reports, pack):
    result = {}
    common = {}
    pooled = {}
    floor = []
    for seed in TARGETS:
        times = {}
        calibration = {}
        groups = {}
        for arm in ARMS:
            rep = reports[f"{seed}_{arm}"]
            rows = rep["逐局"]
            validate(rows, pack, seed, common)
            require(rep["成功分层"] == counts(rows), "分层成功数不一致")
            groups[arm] = {
                t: {r["初态"]: r for r in rows if r["层"] == t} for t in SECTIONS
            }
            calibration[arm] = rep["重载校准"]
            times[arm] = rep["总秒"]
        if not any(
            reports[f"{seed}_{a}"]["成功分层"][s.CONDITIONS[1]]["成功"] for a in ARMS
        ):
            floor.append(seed)
        compare = {}
        for a in ("B", "R"):
            compare[a] = {t: pairs(groups["L"][t], groups[a][t]) for t in SECTIONS}
            for t in SECTIONS:
                for i, delta in compare[a][t]["逐布局差"].items():
                    pooled.setdefault((a, t), {}).setdefault(i, []).append(delta)
            compare[a]["差中差"] = (
                compare[a][s.CONDITIONS[1]]["差"] - compare[a][s.CONDITIONS[0]]["差"]
            )
        result[seed] = {
            "各臂": {a: reports[f"{seed}_{a}"]["成功分层"] for a in ARMS},
            "L减对照": compare,
            "重载校准": calibration,
            "耗时秒": times,
        }
    require(len({tuple(v[0]) for v in common.values()}) == len(common), "独立噪声重复")
    alerts = []
    for ctrl in ("B", "R"):
        arms = [result[seed]["L减对照"][ctrl] for seed in TARGETS]
        if all(a[s.CONDITIONS[1]]["差"] <= -3 for a in arms):
            alerts.append(ctrl + "受扰差")
        if all(a["差中差"] <= -3 for a in arms):
            alerts.append(ctrl + "差中差")
    return {
        "说明": README,
        "逐种子": result,
        "受扰地板效应种子": floor,
        "严重退化提示": None if floor else bool(alerts),
        "触发项": alerts,
        "因重载复现不稳禁止晋级": True,
        "按布局聚类比例差": {
            a: {t: cluster(pooled.get((a, t), {})) for t in SECTIONS}
            for a in ("B", "R")
        },
        "区间说明": "两个训练种子平均后按初态重采样5000次的95%描述区间。同任务布局少，未覆盖全部训练随机性。每个重载模型只校准原筛查的前10个布局，成功相同不代表过程一致。",
    }


def summarize():
    pack, lock = locked()
    reports = {}
    for key, info in lock["检查点"].items():
        folder = OUT / key
        rep = read(folder / "结果.json")
        require(rep["来源"] == info and rep["锁"] == sha(LOCK), "锁或回执来源不符")
        cal = rep["校准逐局"]
        original = read(ROOT / "runs" / info["原组"] / "评估-260.json")["逐局"][:10]
        require(check.compare(original, cal) == rep["重载校准"], "校准重算失败")
        require(
            all(
                read(folder / f"第{i:02d}局.json") == r
                for i, r in enumerate(rep["逐局"], 1)
            ),
            "逐局回执不匹配",
        )
        reports[key] = rep
    summary = analyze(reports, pack)
    summary.update(
        {
            "锁": sha(LOCK),
            "无效初态": [c for c in pack["候选"] if not c["有效"]],
            "回执散列": {k: sha(OUT / k / "结果.json") for k in reports},
        }
    )
    create(OUT / "汇总.json", summary)
    print("已汇总", summary["触发项"], summary["按布局聚类比例差"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group(required=True)
    options.add_argument("--lock", action="store_true")
    options.add_argument("--summarize", action="store_true")
    options.add_argument("--seed", type=int, choices=tuple(TARGETS))
    parser.add_argument("--arm", choices=ARMS)
    args = parser.parse_args()
    require((args.seed is None) == (args.arm is None), "训练种子与臂应同时指定")
    if args.lock:
        create(LOCK, spec(s.prepared()))
        print("已冻结", sha(LOCK))
    elif args.summarize:
        summarize()
    else:
        evaluate(args.seed, args.arm)
