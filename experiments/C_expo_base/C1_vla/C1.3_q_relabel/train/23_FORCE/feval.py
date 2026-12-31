"""只在连续训练进程内评估。复测不进入主效应，受扰结果单列。"""

import hashlib
import random
import time
from contextlib import closing

import jax
import numpy as np
import qstress
from expo_ft.subtasks._storage import write_json
from qcheck_eval import fingerprint
from qstress import (
    CONDITIONS,
    IDS,
    NORM,
    TASK,
    new_env,
    play,
    prepared,
    read,
    replay,
    require,
)

from fbranch import grasp_summary


class ContactTrace:
    """复用旧分段中 40 mm 接近、20 mm 连续五帧提起及分支的失抓代理。"""

    def __init__(self, env, obs):
        self.domain = env._sim.env
        self.goals = {g[0].lower(): g for g in self.domain.parsed_problem["goal_state"]}
        self.target = self.domain.get_object(self.goals["in"][1])
        self.gripper = self.domain.robots[0].gripper
        self.events = []
        self.update(obs)

    def update(self, obs):
        obj = self.domain.sim.data.get_body_xpos("chocolate_pudding_1_main")
        state = np.asarray(obs["state"]).reshape(-1)
        near = float(np.linalg.norm(state[:3] - obj))
        grasp = bool(self.domain._check_grasp(self.gripper, self.target.contact_geoms))
        inside, closed = (
            bool(self.domain._eval_predicate(self.goals[g])) for g in ("in", "close")
        )
        self.events.append(
            [len(self.events), inside, closed, grasp, near, float(obj[2])]
        )

    def summary(self, cut=0):
        e = self.events
        grip = grasp_summary(e, cut)
        near = next((r[0] for r in e if r[4] <= 0.04), None)
        lift = next(
            (
                i
                for i in range(len(e) - 4)
                if min(r[5] - e[0][5] for r in e[i : i + 5]) >= 0.02
            ),
            None,
        )
        # 未入屉时，连续离开 50 mm 后再次进入 40 mm 的次数，仅作二次调整代理。
        outside = 0
        reached = False
        returns = []
        for i, inside, _, _, distance, _ in e:
            if inside:
                break
            if distance <= 0.04:
                if reached and outside >= 2 and i > cut:
                    returns.append(i)
                reached = True
                outside = 0
            elif distance > 0.05:
                outside += 1
            elif outside < 2:
                outside = 0
        return {
            "近物": near,
            "提起": lift,
            "失抓步": grip["loss_steps"],
            "重抓步": grip["regrasp_steps"],
            "二次接近步": returns,
            "轨迹": e,
            "轨迹列": ["步", "入屉", "关屉", "双指接触", "手物距离米", "物高米"],
        }


class WatchedEnv:
    """不改变受扰动作序列，保留前缀与接管动作后的状态观测。"""

    def __init__(self, env):
        self.base = env

    def __getattr__(self, key):
        return getattr(self.base, key)

    def reset(self, init_id=None):
        obs = self.base.reset(init_id=init_id)
        self.record = ContactTrace(self.base, obs)
        return obs

    def step(self, action):
        result = self.base.step(action)
        self.record.update(result[0])
        return result


def evaluate(agent, task, count):
    import numpy as np
    from expo_ft import libero_driver
    from expo_ft.env.libero_pro_adapter import LiberoProEnv, episode_step_limit

    require(
        task.id == TASK and list(task.config.test_init_ids) == list(range(20, 50)),
        "初态错误",
    )
    require(episode_step_limit(task.config, "test") == 200, "评估时限错误")
    rows = []

    class TraceAgent:
        def __init__(self, model):
            self.model = model

        def replace(self, **kwargs):
            return TraceAgent(self.model.replace(**kwargs))

        def sample_actions(self, obs, **kwargs):
            row = rows[-1]
            plan, model, info = self.model.sample_actions(obs, **kwargs)
            require(
                np.shape(plan) == (10, 7) and np.isfinite(np.asarray(plan)).all(),
                "采样异常",
            )
            row["逐块随机键"].append(
                np.asarray(jax.random.key_data(self.model.rng)).tolist()
            )
            if row["步"] == 0:
                row["随机键"] = np.asarray(jax.random.key_data(self.model.rng)).tolist()
                row["下一键"] = np.asarray(jax.random.key_data(model.rng)).tolist()
                row["首块"] = np.asarray(plan).tolist()
                require(
                    np.shape(plan) == (10, 7) and kwargs["only_base_actions"],
                    "非预期采样",
                )
                key = jax.random.fold_in(
                    jax.random.fold_in(jax.random.PRNGKey(42), 0), row["初态"]
                )
                np.testing.assert_array_equal(row["随机键"], np.asarray(key))
            return plan, TraceAgent(model), info

    class TraceEnv(LiberoProEnv):
        def reset(self, init_id=None):
            obs = super().reset(init_id)
            self.goals = {
                g[0].lower(): g for g in self._sim.env.parsed_problem["goal_state"]
            }
            require(set(self.goals) == {"in", "close"}, "任务谓词错误")
            self.row = {
                "初态": int(init_id),
                "步": 0,
                "入屉": None,
                "关屉": None,
                "初始观测": {
                    k: fingerprint(obs[k]) for k in ("image", "wrist_image", "state")
                },
            }
            self.row.update(
                逐块随机键=[], 动作=[], 初始物理与观测=qstress.trace(self, obs)
            )
            self.record = ContactTrace(self, obs)
            rows.append(self.row)
            self.digest = hashlib.sha256()
            self.track()
            return obs

        def track(self):
            for goal, tag in [("in", "入屉"), ("close", "关屉")]:
                if self.row[tag] is None and self._sim.env._eval_predicate(
                    self.goals[goal]
                ):
                    self.row[tag] = self.row["步"]

        def step(self, action):
            self.row["动作"].append(np.asarray(action).tolist())
            self.digest.update(np.asarray(action).tobytes())
            result = super().step(action)
            self.record.update(result[0])
            if result[2] or result[3] or self.row["步"] == 199:
                self.row["恢复诊断"] = self.record.summary()
            self.row["动作摘要"] = self.digest.hexdigest()
            self.row["步"] += 1
            self.track()
            return result

    metrics = libero_driver.evaluate(
        TraceAgent(agent.cache_infer_params()),
        [task],
        count,
        42,
        5,
        "test",
        sft_only=True,
        env_factory=TraceEnv,
    )
    require(
        metrics["teacher_calls"] == 0
        and metrics["sft_only"]
        and metrics["split"] == "test",
        "评估配置错误",
    )
    require([r["初态"] for r in rows] == list(range(20, 20 + count)), "初态集合错误")
    for row, t in zip(rows, metrics["tasks"][TASK]["trials"], strict=True):
        require((row["初态"], row["步"]) == (t["init_id"], t["steps"]), "轨迹步数错误")
        require("恢复诊断" in row, "缺少终局恢复诊断")
        row["整任务成功"] = bool(t["success"])
        require(
            0 < row["步"] <= 200 and (row["整任务成功"] or row["步"] == 200), "时限错误"
        )
        row["超时"] = row["步"] == 200 and not row["整任务成功"]
        row["入屉后至结束"] = (
            row["步"] - row["入屉"] if row["入屉"] is not None else None
        )
        require(not row["整任务成功"] or row["入屉"] is not None, "成功却未入屉")
        require(len(row["逐块随机键"]) == (row["步"] + 4) // 5, "采样块数不符")
    return rows, metrics


def stress(agent, task, folder, update, seed, arm):
    """仅在预注册训练种子的常规评估完成后调用，保留异常，不回滚有效常规结果。"""
    import numpy as np

    started = time.monotonic()
    rows = []
    report = {
        "组": folder.name,
        "训练种子": int(seed),
        "更新": int(update),
        "臂": arm,
        "逐局": rows,
        "通过": False,
    }
    state = np.random.get_state()
    try:
        require(
            seed in (842, 942)
            and arm in ("B", "BP", "M", "T", "D", "U", "E10")
            and update == 260
            and int(agent.actor_train_state.step) == update,
            "受扰预注册范围不符",
        )
        require(
            task.id == TASK
            and task.config.eval_max_episode_steps == 200
            and agent.replan_steps == 5,
            "受扰任务参数不符",
        )
        pre = read(folder / "预检.json")
        require(
            pre["归一化散列"] == NORM and pre["臂"] == arm and pre["训练种子"] == seed,
            "归一化、臂或训练种子变化",
        )
        require(read(folder / "评估-260.json")["局数"] == 30, "应先完成常规评估")
        pack = prepared()
        report.update(
            {
                "注册散列": pack["注册散列"],
                "快照散列": pack["快照散列"],
                "归一化散列": NORM,
                "LoRA散列": read(folder / "诊断-260.json")["LoRA散列"],
            }
        )
        model = agent.cache_infer_params()
        for snap in pack["快照"]:
            with closing(WatchedEnv(new_env(task.config))) as env:
                obs, current = replay(env, snap)
                require(
                    all(snap[k] == v for k, v in current.items()),
                    "不同臂的起点未实现逐位复现",
                )
                row = play(model, env, obs, seed, snap["初态"])
                row["恢复诊断"] = env.record.summary(cut=15)
                rows.append({**row, "条件": snap["条件"], "快照": current["快照"]})
        sham, disturb = (
            {r["初态"] for r in rows if r["条件"] == c and r["成功"]}
            for c in CONDITIONS
        )
        report.update(
            {
                "初态数": len(IDS),
                "扰动成功": len(disturb),
                "对照成功": len(sham),
                "扰动独胜": sorted(disturb - sham),
                "扰动独负": sorted(sham - disturb),
                "通过": True,
            }
        )
    except Exception as exc:  # noqa: BLE001  补充复测故障单独留证，不能覆盖主指标
        report["错误"] = str(exc)[:360]
        report["错误类型"] = type(exc).__name__
    finally:
        np.random.set_state(state)
    report["秒"] = time.monotonic() - started
    write_json(folder / "受扰-260.json", report)
    print("受扰独立报告", {k: v for k, v in report.items() if k != "逐局"}, flush=True)
    return report["通过"]


def divergence(a, b):
    diff = [k for k in a if a[k] != b[k]]
    if not diff:
        return None
    report = {"初态": a["初态"], "差异": diff}
    for k in ("动作", "逐块随机键"):
        if k in diff:
            t = next(
                (i for i, (x, y) in enumerate(zip(a[k], b[k])) if x != y),
                min(len(a[k]), len(b[k])),
            )
            report["首次分歧" + k] = t + 1
    if "首块" in diff:
        report["首块最大绝对差"] = float(
            np.abs(np.asarray(a["首块"]) - np.asarray(b["首块"])).max()
        )
    return report


def stage(agent, task, update, folder, seed, arm, model_sha, norm_sha):
    """训练的 Python/NumPy 状态完整还原；JAX 模型不变，评估另起固定键。"""
    state = random.getstate(), np.random.get_state(), fingerprint(agent.rng)
    begin = time.monotonic()
    try:
        rows, metric = evaluate(agent, task, 10 if arm == "CHECK" else 30)
        base = {
            "组": folder.name,
            "臂": arm,
            "训练种子": seed,
            "评估种子": 42,
            "更新": update,
            "LoRA散列": model_sha,
            "归一化散列": norm_sha,
            "训练随机键": state[2],
        }
        result = dict(
            **base,
            评估秒=time.monotonic() - begin,
            未入屉=sum(r["入屉"] is None for r in rows),
            入屉后未完成=sum(
                r["入屉"] is not None and not r["整任务成功"] for r in rows
            ),
            超时=sum(r["超时"] for r in rows),
            局数=len(rows),
            曾入屉=sum(r["入屉"] is not None for r in rows),
            曾关屉=sum(r["关屉"] is not None for r in rows),
            整任务成功=sum(r["整任务成功"] for r in rows),
            逐局=rows,
            评估=metric,
        )
        write_json(folder / f"评估-{update:03d}.json", result)
        print(
            "进程内评估",
            {k: v for k, v in result.items() if k not in ("逐局", "评估")},
            flush=True,
        )
        stable = None
        if arm == "CHECK" or update == 130:
            extra, _ = evaluate(agent, task, 10)
            diffs = [
                z
                for a, b in zip(rows[:10], extra, strict=True)
                if (z := divergence(a, b))
            ]
            stable = not diffs
            write_json(
                folder / f"复测-{update:03d}.json",
                dict(
                    **base,
                    稳定=stable,
                    差异=diffs,
                    逐局=extra,
                    成功翻转数=sum("整任务成功" in d["差异"] for d in diffs),
                ),
            )
        stress_ok = (
            stress(agent, task, folder, update, seed, arm) if update == 260 else None
        )
        return stable, stress_ok
    finally:
        random.setstate(state[0])
        np.random.set_state(state[1])
        require(fingerprint(agent.rng) == state[2], "训练随机流被改变")
