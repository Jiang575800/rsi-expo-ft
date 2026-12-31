"""从新引导局复演、按模型提交事件取窗、5 次 LoRA 更新并撤教师配对评测。"""

from worker import D, digest, verify, CASES, read, save, package, u, s
from contract import validate, schedule, tag, stable, check
from contextlib import closing
import time
import numpy as np
import pilot

TRAIN = 621
EVAL = 812701
TEST = list(range(20, 25))


def replay(task, base, menu):
    labels = read(D / "answer-labels.json")
    check(
        labels["input_sha"] == digest(D / "episodes.zip") and labels["plan_sha"] == digest(D / "plan.json"),
        "输入不一致",
    )
    check(sorted(x["id"] for x in labels["reviews"]) == sorted(i for i, _ in CASES), "局数不一致")
    audits = []
    windows = []
    data = []
    for i, seed in CASES:
        p = D / f"guided-{i}.json"
        d = read(p)
        a = read(D / f"base-{i}.json")
        check(d["seed"] == seed and d["init"] == i and not a["put_steps"], "配对错误")
        (review,) = [r for r in labels["reviews"] if r["id"] == i]
        audit = validate(d, review, digest(p))
        audit.update(pair=s.check_pair(a, d), base=bool(a["success"]))
        audits.append(audit)
        check(
            len(d["decisions"]) > 0
            and all(
                v["t"] == 5 * (j + 1)
                and v["choice"] == read(D / f"answer-g{v['t']}.json")["choices"][str(i)]
                and v["input_sha"] == digest(D / f"g{v['t']}.zip")
                for j, v in enumerate(d["decisions"])
            ),
            "在线教师记录不符",
        )
        switch = next((v["t"] for v in d["decisions"] if v["choice"] == "PUT"), None)
        check(
            switch == d["cut"]
            and all(
                v["prompt"] == menu["PUT" if switch and switch < v["step"] <= switch + 50 else "MAIN"]
                for v in d["rows"]
            ),
            "切令与执行不符",
        )
        points = {w["start"]: w for w in audit["windows"]}
        if not points:
            continue
        with closing(u.Factory(task, "train")()) as env:
            obs = env.reset(init_id=i)
            sense = base.Sensors(env)
            check(base.fingerprint(env, obs) == d["start"], "初始指纹漂移")
            for j, v in enumerate(d["rows"]):
                if j in points:
                    w = points[j]
                    item = {k: np.asarray(obs[k]).copy() for k in ("image", "wrist_image", "state")}
                    block = d["rows"][j : j + 10]
                    item["actions"] = np.asarray([x["action"] for x in block], np.float32)
                    check(
                        item["actions"].shape == (10, 7)
                        and item["state"].shape == (8,)
                        and item["image"].shape == item["wrist_image"].shape == (256, 256, 3)
                        and tag(block) == w["actions_sha"],
                        "监督样本错误",
                    )
                    data.append(item)
                    windows.append(w)
                obs, _, done, timeout = env.step(np.asarray(v["action"], np.float32))
                sensors = sense.read(obs)
                check(
                    base.fingerprint(env, obs) == v["state"]
                    and done == (j + 1 == d["step"])
                    and not timeout
                    and all(sensors[k] == v[k] for k in ("closed", "placed", "double_contact", "contact"))
                    and abs(sensors["bowl_height"] - v["bowl_height"]) < 1e-8,
                    "仿真复演漂移",
                )
            print("逐步复验通过", i, d["step"], len(points))
    save(D / "reviewed.json", dict(audits=audits, windows=windows))
    ids = schedule(windows)
    np.savez_compressed(D / "samples.npz", **{k: np.stack([v[k] for v in data]) for k in data[0]})
    with np.load(D / "samples.npz", allow_pickle=False) as cache:
        for j, row in enumerate(data):
            for k, x in row.items():
                check(np.array_equal(x, cache[k][j]), "缓存往返不一致")
    return data, windows, ids


def tensor(state, actor):
    import jax, hashlib

    return {
        k: hashlib.sha256(np.asarray(v).tobytes()).hexdigest()
        for k, v in jax.device_get(pilot.trainable(state, actor)).items()
    }


def fit(actor, state, main, data, windows, ids, menu):
    import jax
    import openpi.training.sharding as sh
    from expo_ft.libero_driver import encode_aux_batch

    def encode(rows):
        return encode_aux_batch(rows, actor.input_transforms, actor.input_model_transforms, 7)

    def convert(batch):
        return jax.tree.map(
            lambda x: jax.device_put(x, actor.data_sharding), actor.prepare_batch_for_actor(batch)
        )

    key = jax.random.PRNGKey(TRAIN)
    logs = []
    before = tensor(state, actor)
    with sh.set_mesh(actor.mesh):
        for j, indices in enumerate(ids):
            primary = convert(encode([main[j, k] for k in range(6)]))
            names = [windows[k]["label"] for k in indices]

            def batch(labels):
                return encode(
                    [
                        {**{f: v.copy() for f, v in data[k].items()}, "prompt": menu[label]}
                        for k, label in zip(indices, labels)
                    ]
                )

            aux = batch(names)
            control = batch(["MAIN", "MAIN"])
            check(
                names == ["CLOSE", "PUT"]
                and all(
                    not np.array_equal(x, y)
                    for x, y in zip(aux["tokenized_prompt"], control["tokenized_prompt"])
                ),
                "子指令未进入编码",
            )
            for field in ("image", "state", "full_actions"):
                check(
                    all(
                        np.array_equal(a, b)
                        for a, b in zip(jax.tree.leaves(aux[field]), jax.tree.leaves(control[field]))
                    ),
                    "动作或观测变化",
                )
            state, info = actor.train_step_with_subtasks(
                key, state, primary, convert(aux), np.float32(0.25)
            )
            vals = {k: float(v) for k, v in jax.device_get(info).items()}
            check(
                int(state.step) == j + 1
                and np.isfinite(list(vals.values())).all()
                and vals["actor_sub_loss"] > 0
                and np.isclose(
                    vals["actor_loss"],
                    vals["actor_main_loss"] + 0.25 * vals["actor_sub_loss"],
                    rtol=1e-4,
                    atol=1e-6,
                ),
                "损失或步数核对失败",
            )
            logs.append(dict(step=j + 1, ids=indices, labels=names, **vals))
            print("更新", logs[-1], flush=True)
            save(D / "progress.json", logs, update=True)
    after = tensor(state, actor)
    count = sum(after[k] != before[k] for k in before)
    check(count > 0 and int(state.step) == 5, "LoRA 未更新")
    np.savez(D / "lora.npz", **jax.device_get(pilot.trainable(state, actor)))
    with np.load(D / "lora.npz", allow_pickle=False) as checkpt:
        for k, v in jax.device_get(pilot.trainable(state, actor)).items():
            check(np.array_equal(v, checkpt[k]), "导出张量不一致")
    save(
        D / "update.json",
        dict(loss=logs, before=before, after=after, changed=count, lora=digest(D / "lora.npz")),
    )
    return state


def evaluate(task, base, actor, state, title):
    import jax

    policy = u.FrozenAgent(actor, actor.inference_state(state), jax.random.PRNGKey(42))
    check(tensor(state, actor) == tensor(policy.state, actor), "评测与当前权重不符")
    summary = []
    for i in TEST:
        d = s.rollout(base, policy, u.Factory(task, "test"), i, EVAL, "A", teacher=None)
        assert (
            not d["decisions"]
            and not d["put_steps"]
            and d["cut"] is None
            and all(v["prompt"] == s.MAIN for v in d["rows"])
        )
        assert d["success"] == (d["rows"][-1]["placed"] and d["rows"][-1]["closed"])
        save(D / f"{title}-{i}.json", d)
        summary.append(
            dict(
                init=i,
                seed=EVAL,
                start=d["start"],
                steps=d["step"],
                success=d["success"],
                stable=stable(d["rows"]),
                placed=d["rows"][-1]["placed"],
                closed=d["rows"][-1]["closed"],
                calls=len(d["decisions"]),
                put_steps=d["put_steps"],
            )
        )
        print(title, summary[-1], flush=True)
    return summary


def main():
    check((D / "worker.done").exists(), "未完成采集")
    task, menu = verify()
    import task1_zero_api as base
    import jax

    check(len(jax.devices()) == 1 and jax.devices()[0].platform == "gpu", "单卡配置异常")
    # 采集退出后先测同一留出集的起点，与局后只读复盘重叠；未收齐所有回执前绝不更新。
    actor, state = pilot.init_model(u, task)
    initial = evaluate(task, base, actor, state, "initial")
    limit = time.monotonic() + 900
    while not (D / "answer-labels.json").exists():
        if time.monotonic() > limit or (D / "STOP").exists():
            raise TimeoutError("未收到标注")
        time.sleep(2)
    data, windows, ids = replay(task, base, menu)
    rng = np.random.default_rng(TRAIN)
    main_ids = np.stack([rng.choice(30, 6, replace=False) for _ in ids])
    demos, spec = pilot.demos(task, main_ids, TRAIN)
    save(
        D / "protocol.json",
        dict(
            checkpoint=u.WEIGHTS,
            cases=CASES,
            train_seed=TRAIN,
            test_seed=EVAL,
            test=TEST,
            demos=spec,
            demo_sha=task.demo_sha256,
            ids=ids,
            cache=digest(D / "samples.npz"),
            coef=0.25,
            lr=pilot.LR,
            sources={p.name: digest(p) for p in D.glob("*.py")},
            teacher_eval=False,
        ),
    )
    state = fit(actor, state, demos, data, windows, ids, menu)
    result = evaluate(task, base, actor, state, "final")
    check([x["start"] for x in initial] == [x["start"] for x in result], "评测初态不匹配")
    save(
        D / "summary.json",
        dict(initial=initial, final=result, updates=int(state.step), train_windows=len(windows)),
    )
    files = [
        "summary.json",
        "update.json",
        "reviewed.json",
        "protocol.json",
        "learn-egl.json",
        "worker-egl.json",
    ]
    files.extend(f"{stage}-{i}.json" for stage in ("initial", "final") for i in TEST)
    package("verified", dict(step=5, weight=u.WEIGHTS), {p: (D / p).read_bytes() for p in files})
    (D / "learn.done").write_text(str(time.time()))


if __name__ == "__main__":
    main()
