"""任务 5 三个固定池模型在同一进程内复核。只读原回执和检查点，结果单列。
默认种子 142 用 520 终点的三臂。种子 242 的 260 步用原三臂，520 步用完整重跑。
可用 --keys 按 B、L、R 顺序明确指定回执键。反向独立进程用 --order RLB。
"""

import argparse
import fcntl
import gc
import json
import os
import re
import statistics
import time
from pathlib import Path

import qcheck_eval as ev
from qcheck_eval import CODE, ROOT, fingerprint, read, require, save, sha

IDS = list(range(20, 50))
PLAN = "75985fed62e641a9ecc85218fc65a79ba1d894c217562d6ef767edba9db430d0"
ARMS = "BLR"


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, choices=[142, 242], required=True)
    p.add_argument("--step", type=int, choices=[260, 520], required=True)
    p.add_argument("--order", choices=["BLR", "RLB"], default="BLR")
    p.add_argument("--attempt", default="v1")
    p.add_argument("--keys", nargs=3)
    p.add_argument(
        "--dry-check", action="store_true", help="只读核对回执与检查点，不初始化模型"
    )
    a = p.parse_args()
    require(re.fullmatch("[a-zA-Z0-9_-]+", a.attempt), "非法编号")
    end = 520 if a.seed == 142 else a.step
    a.keys = a.keys or [f"100_{arm}_{a.seed}_{end}" for arm in ARMS]
    return a


def verify(rows):
    require(
        [r["初态"] for r in rows] == IDS
        and all(
            type(r["整任务成功"]) is bool
            and 0 < r["步"] <= 200
            and (r["入屉"] is not None if r["整任务成功"] else r["步"] == 200)
            for r in rows
        ),
        "评估初态、时间或事件异常",
    )


def sources(a):
    """只允许同版本、同一清单、同一批次三组中的已提交检查点。"""
    require(sha(ROOT / "plan.json") == PLAN, "固定池清单改变")
    refs, originals = {}, {}
    shared = None
    for arm, key in zip(ARMS, a.keys, strict=True):
        require(re.fullmatch("[a-zA-Z0-9_]+", key), "非法回执名")
        receipt = ROOT / "receipts" / f"{key}.ok.json"
        d = read(receipt)
        spec = d["spec"]
        name = d["name"]
        require(
            d["key"] == key
            and d["ok"]
            and d["rc"] == 0
            and re.fullmatch(re.escape(key) + r"(?:_r[1-9][0-9]*)?", name)
            and d["script"] == spec["script"] == "qtrain.py"
            and d["plan"] == PLAN
            and spec["arm"] == arm
            and spec["seed"] == a.seed
            and spec["end"] >= a.step,
            "不是已完成的同种子训练臂",
        )
        f = ROOT / "runs" / name
        ckpt = f / "checkpoints" / str(a.step)
        pre = read(f / "预检.json")
        final = read(f / "完成.json")
        path = f / f"评估-{a.step:03d}.json"
        old = read(path)
        verify(old["逐局"])
        lora = final["LoRA散列"][str(a.step)]
        require(
            pre["清单散列"] == PLAN
            and d["sha"] == pre["代码散列"]["qtrain.py"]
            and pre["评估初态"] == IDS
            and old["评估种子"] == pre["评估种子"] == 42
            and pre["训练种子"] == final["训练种子"] == old["训练种子"] == a.seed
            and pre["组"] == final["组"] == old["组"] == name
            and pre["屏蔽"]["屏蔽组"] == arm
            and final["更新"] == spec["end"]
            and old["更新"] == a.step
            and old["整任务成功"] == sum(r["整任务成功"] for r in old["逐局"])
            and final["Q与编辑器及温度更新"] == [0] * 4
            and lora == read(f / f"诊断-{a.step:03d}.json")["LoRA散列"]
            and read(ckpt / "_CHECKPOINT_METADATA")["commit_timestamp_nsecs"] > 0,
            "训练原回执、版本或提交状态不符",
        )
        common = {
            k: pre[k]
            for k in (
                "初始演员散列",
                "归一化散列",
                "行号摘要",
                "训练在线动作散列",
                "代码散列",
                "训练批量",
                "更新点",
                "基座",
                "JAX",
                "NumPy",
            )
        }
        if shared is None:
            shared = common
        require(common == shared, "配对训练配置、批次、版本或基座不一致")
        for rel in (
            "train_pi_robo.py",
            "expo_ft/libero_driver.py",
            "expo_ft/agents/alg/expo_ft.py",
        ):
            require(
                sha(CODE / rel) == common["代码散列"][Path(rel).name], "环境版本变化"
            )
        refs[arm] = {
            "任务": key,
            "运行": name,
            "训练回执": sha(receipt),
            "原评估": sha(path),
            "LoRA": lora,
            "检查点": {
                s: sha(ckpt / s)
                for s in ("_CHECKPOINT_METADATA", "agent/_METADATA", "params/_METADATA")
            },
        }
        originals[arm] = old["逐局"]
    require(len({r["LoRA"] for r in refs.values()}) == 3, "三臂权重没有分开")
    return {
        "模型": refs,
        "共同配置": shared,
        "清单": PLAN,
        "评估入口": sha(Path(ev.__file__)),
        "脚本": sha(Path(__file__)),
    }, originals


def pair(left, right):
    """记录左臂减右臂的配对结果。只在共同入屉的初态比较时间。"""
    verify(left)
    verify(right)
    rows = list(zip(left, right, strict=True))
    win = [a["初态"] for a, b in rows if a["整任务成功"] and not b["整任务成功"]]
    lose = [a["初态"] for a, b in rows if b["整任务成功"] and not a["整任务成功"]]
    delta = [
        a["入屉"] - b["入屉"] for a, b in rows if None not in (a["入屉"], b["入屉"])
    ]
    return {
        "独胜": win,
        "独负": lose,
        "成功差": len(win) - len(lose),
        "共同入屉": len(delta),
        "首次入屉步差中位数": statistics.median(delta) if delta else None,
    }


def counts(rows):
    return {
        "成功": sum(r["整任务成功"] for r in rows),
        "未入屉": sum(r["入屉"] is None for r in rows),
        "入屉后未完成": sum(
            r["入屉"] is not None and not r["整任务成功"] for r in rows
        ),
        "超时": sum(r["步"] == 200 and not r["整任务成功"] for r in rows),
    }


def aligned(x, y):
    return all(
        a[k] == b[k]
        for a, b in zip(x, y, strict=True)
        for k in ["初态", "初始观测", "随机键", "下一键"]
    )


def summarize(old, new):
    result = {}
    for key, rows in (("原训练进程", old), ("本次同进程", new)):
        result[key] = {arm: counts(rows[arm]) for arm in ARMS}
        result[key].update({"L减" + arm: pair(rows["L"], rows[arm]) for arm in "BR"})
    result["本次减原训练进程"] = {
        arm: dict(pair(new[arm], old[arm]), 逐局差异=ev.compare(old[arm], new[arm]))
        for arm in ARMS
    }
    result["初始观测和首块噪声一致"] = all(aligned(new["B"], new[arm]) for arm in "LR")
    return result


def launch(a, out, folder, meta, originals):
    start = time.monotonic()
    ev.IDS = IDS
    entry = ev.prepare(folder, resume=True)
    import jax
    import numpy as np
    import orbax.checkpoint as ocp
    from expo_ft import libero_driver
    from expo_ft.agents.alg.expo_ft import restore_checkpoint
    from expo_ft.agents.vla.pi05 import _jitted_infer

    def manager(arm):
        p = ROOT / "runs" / meta["模型"][arm]["运行"] / "checkpoints"
        handlers = {k: ocp.PyTreeCheckpointHandler() for k in ("agent", "params")}
        opt = ocp.CheckpointManagerOptions(
            read_only=True, create=False, enable_async_checkpointing=False
        )
        return ocp.CheckpointManager(str(p), item_handlers=handlers, options=opt)

    class Pinned:
        def all_steps(self):
            return (a.step,)

        def restore(self, requested, **kwargs):
            require(requested in (None, a.step), "检查点漂移")
            return first.restore(a.step, **kwargs)

    def check(
        flags, tasks, agent, processor, pinned, save_checkpoint, log_dir, start_step
    ):
        require(
            flags.resume
            and flags.libero_eval_only
            and not flags.decision_enabled
            and not flags.hindsight_enabled
            and not flags.overwrite
            and len(tasks) == 1
            and (flags.seed, flags.replan_steps, agent.N, start_step)
            == (42, 5, 8, a.step),
            "只读配置或恢复步数错误",
        )
        cfg = flags.config
        norm = sha(Path(cfg.pi05_assets_dir) / cfg.pi05_asset_id / "norm_stats.json")
        common = meta["共同配置"]
        require(
            norm == common["归一化散列"]
            and cfg.pi05_weight_loader_path == common["基座"]
            and jax.__version__ == common["JAX"]
            and np.__version__ == common["NumPy"],
            "归一化、版本或基座异常",
        )
        new, records = {}, {}
        actor = agent.actor
        size = getattr(_jitted_infer, "_cache_size", lambda: None)
        last = time.monotonic()
        for pos, arm in enumerate(a.order):
            if pos:
                # 只复用结构及分片。每次明确从该臂的磁盘权重恢复并验证，推理缓存重新建立。
                with manager(arm) as other:
                    require(a.step in other.all_steps(), "缺少指定检查点")
                    recovered = restore_checkpoint(
                        other, agent.replace(_infer_cache=None), step=a.step
                    )
                    require(type(recovered.actor) is type(actor), "演员类型有变")
                    agent = recovered.replace(actor=actor, _infer_cache=None)
                    del recovered
                gc.collect()
            require(
                agent.actor is actor
                and int(agent.actor_train_state.step) == a.step
                and all(
                    int(x.step) == 0
                    for x in (
                        agent.critic,
                        agent.filter_critic,
                        agent.edit_actor,
                        agent.temp,
                    )
                ),
                "推理入口、步数或训练类型有变",
            )
            state = agent.actor_train_state
            lora = fingerprint(state.params.filter(actor.train_config.trainable_filter))
            require(lora == meta["模型"][arm]["LoRA"], "载入的 LoRA 与原训练指纹不符")
            info = {
                "LoRA": lora,
                "演员参数": fingerprint(state.params),
                "归一化": norm,
                "编译缓存前": size(),
            }
            del state
            now = time.monotonic()
            info["加载核验秒"] = now - (start if not pos else last)
            rows = ev.evaluate(agent, tasks[0])
            verify(rows)
            info.update({"编译缓存后": size(), "评估秒": time.monotonic() - now})
            new[arm] = rows
            records[arm] = info
            save(folder / (arm + ".json"), {"指纹": info, "逐局": rows})
            print("同进程复测", arm, counts(rows), info, flush=True)
            last = time.monotonic()
        result = summarize(originals, new)
        cache = [records[arm]["编译缓存后"] for arm in a.order]
        stable = cache[0] is not None and cache[0] > 0 and len(set(cache)) == 1
        result.update(
            {
                "齐备": True,
                "编号": a.attempt,
                "目录": folder.name,
                "训练种子": a.seed,
                "检查点": a.step,
                "评估种子": 42,
                "初态": IDS,
                "顺序": a.order,
                "来源": meta,
                "加载核验": records,
                "逐局": new,
                "推理编译缓存数量稳定": stable,
                "同进程配对可用": stable and result["初始观测和首块噪声一致"],
                "说明": "仅作固定初态复测，不能替代原评估或改变晋级。反序同时改变进程与顺序，差异不归因于单一因素。",
            }
        )
        opposite = out.parent / f"{a.seed}_{a.step}_{a.order[::-1]}" / "result.json"
        if opposite.exists():
            ref = read(opposite)
            require(
                ref["来源"] == meta
                and ref["顺序"] == a.order[::-1]
                and all(
                    records[k]["演员参数"] == ref["加载核验"][k]["演员参数"]
                    for k in ARMS
                ),
                "反向进程的来源或参数不一致",
            )
            result["反向进程核对"] = {
                "文件散列": sha(opposite),
                "参照顺序": ref["顺序"],
                "参照配对可用": ref["同进程配对可用"],
                "本次减参照": {
                    k: dict(
                        pair(new[k], ref["逐局"][k]),
                        逐局差异=ev.compare(ref["逐局"][k], new[k]),
                    )
                    for k in ARMS
                },
            }
        require(sources(a)[0] == meta, "执行中输入有变")
        result["总秒"] = time.monotonic() - start
        save(folder / "result.json", result)
        save(out / "result.json", result)
        print(
            "复测完成",
            a.order,
            result["本次同进程"],
            "配对可用",
            result["同进程配对可用"],
            flush=True,
        )

    with manager(a.order[0]) as first:
        require(a.step in first.all_steps(), "首臂检查点缺失")
        entry.initialize_checkpoint_dir = lambda *args, **kwargs: (Pinned(), True)
        libero_driver.run_training = check
        entry.app.run(entry.main)


def main():
    os.umask(0o077)
    a = parse()
    meta, originals = sources(a)
    if a.dry_check:
        print(json.dumps(meta, ensure_ascii=False))
        return
    out = ROOT / "joint" / a.attempt / f"{a.seed}_{a.step}_{a.order}"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "joint.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (out / "result.json").exists():
            r = read(out / "result.json")
            require(
                r["来源"] == meta and r["顺序"] == a.order and r["齐备"], "已有不同结果"
            )
            print("同一结果已留存，保留原件")
            return
        launch(a, out, out / f"trial-{time.time_ns()}", meta, originals)


if __name__ == "__main__":
    main()
