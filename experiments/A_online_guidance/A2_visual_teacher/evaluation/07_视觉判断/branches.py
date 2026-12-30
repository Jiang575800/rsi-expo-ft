"""任务 1 首批 G 新切点续跑。仅接受已分流的 GPT 首切点，不启动旧实验调度器。"""
import fcntl
import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SEED = 4200042
WEIGHT = "654daa75ecf87cefef88bac3cc14864d66e8771a9357c8dc736cd5cbdfef8775"
ARCHIVE = "42efbb3d9dde4ee1151191b602a4c9a0ce244cd9c3634978fb78e76d5b143322"
CODE = {
    "stagecode/stage_run.py": "49602347b2698e1e8a9106a97a1c025d815edc8b3992f84bd746d6424049a0f7",
    "stagecode/stage_model.py": "69cf128bfe15acf00e01c8053e0beb13a41e8dee85675cdfdd6e3e84e035989e",
    "v1/rsi_single.py": "1d61d6830f3f808b7ac4fd8d842a34d5428aef07223762a1df98725df135f096",
    "v1/sparse.py": "c723982113e316279e4494c745137ba94e19766a1b2dd6621236e55b189b037d",
}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load():
    for path, digest in CODE.items():
        require(sha(ROOT / path) == digest, f"历史代码摘要不符 {path}")
    os.environ["GUIDE_ROOT"] = str(ROOT)
    os.environ["GUIDE_OUTPUT"] = str(HERE)
    os.environ["RSI_RENDER_REPORT"] = str(HERE / "branch-render.json")
    sys.path.insert(0, str(ROOT / "stagecode"))
    import stage_model as sm
    import stage_run as sr
    for mod, name in zip((sr, sm, sm.u, sm.s), CODE):
        require(Path(mod.__file__).resolve() == ROOT / name, f"模块位置变化 {name}")
    cfg, _, weight = sm.settings(1)
    require(weight == WEIGHT, "权重标识不符")
    batch = ROOT / "stage" / "batches" / f"t1-{SEED}"
    combined = hashlib.sha256()

    def include(path):
        raw = path.read_bytes()
        combined.update(hashlib.sha256(raw).digest())
        return json.loads(raw)

    meta = include(batch / "protocol.json")
    require((meta["main"], meta["next"], meta["weight"], meta["length"], meta["cap"],
             meta["stability"], meta["seed"], meta["task"]) ==
            (cfg.main_command, sm.NEXT[1], WEIGHT, 50, 250, 5, SEED, 1), "历史协议不符")
    items = include(batch / "result.json")["items"]
    require([x["init"] for x in items] == list(range(20, 50)), "历史布局不全")
    archive = {}
    for x in items:
        i = x["init"]
        a = include(batch / x["session"] / f"{i:02d}" / "A.json")
        require((a["init"], a["task"], a["seed"], a["cap"]) == (i, 1, SEED, 250)
                and sr.first(a) == x["anchor"] and sr.brief(a, x["anchor"]) == x["arms"]["A"],
                f"布局 {i} 的主令基线与旧回执不符")
        archive[i] = (a, x["arms"])
    require(combined.hexdigest() == ARCHIVE, "历史协议、批次结果或逐步 A 记录已改变")
    return sm, sr, cfg, archive


def validate(plan, archive):
    require(isinstance(plan, list) and len(plan) <= 30, "决策清单格式或长度错误")
    jobs = {}
    for item in plan:
        i, seed, t = item["init"], item["seed"], item["cut"]
        require(type(i) is int and i in archive and i not in jobs and
                type(seed) is int and seed == SEED, "布局或种子不符，或存在重复布局")
        a, arms = archive[i]
        require(type(t) is int and 0 < t < a["step"] and t % 5 == 0, f"布局 {i} 切点无效")
        require(t not in (arms["S"]["cut"], arms["M"]["cut"]), f"布局 {i} 切点应复用")
        jobs[i] = t
    return jobs


def checked_rollout(sr, cfg, model, a, t):
    # 原 rollout 在切点先以主令试算，再以同一随机键和画面执行短令。
    # 这里另核对主令编码和最大动作差，保持原逐项相等标准。
    base, agent, factory = model
    old = a["blocks"][t // 5]
    probe = {}

    def sample(cur, key, obs, prompt):
        if probe:
            return base.sample(cur, key, obs, prompt)
        require(prompt == old["prompt"] == cfg.main_command and key.tolist() == old["key"],
                "主令试算的指令或切点随机键不符")
        tokens = base.token_digest(cur, obs, prompt)
        require(tokens == old["tokens"], "主令试算的提示编码不符")
        actions, rng = base.sample(cur, key, obs, prompt)
        saved = a["rows"][t:t + 5]
        delta = max(abs(u - v) for x, y in zip(actions, saved)
                    for u, v in zip(x.tolist(), y["action"]))
        require(delta == 0, f"布局 {a['init']} 切点 {t} 主令动作偏差 {delta}，禁止复用")
        probe.update(tokens=tokens, key=old["key"], controls=len(saved), max_abs=delta,
                     prefix_steps=t, cut_state=a["rows"][t - 1]["state"])
        return actions, rng

    api = SimpleNamespace(sample=sample, fingerprint=base.fingerprint, token_digest=base.token_digest)
    g = sr.rollout((api, agent, factory), cfg, SEED, a["init"], a, t, 50)
    require(probe and g["verified"], "未通过切点复核")
    return dict(probe=probe, trajectory=g, archive=ARCHIVE, weight=WEIGHT, code=CODE)


def verify(sr, cfg, a, t, saved):
    g, probe = saved["trajectory"], saved["probe"]
    old = a["blocks"][t // 5]
    require(saved["archive"] == ARCHIVE and saved["weight"] == WEIGHT and saved["code"] == CODE
            and probe == dict(tokens=old["tokens"], key=old["key"], controls=min(a["step"] - t, 5),
                              max_abs=0, prefix_steps=t, cut_state=a["rows"][t - 1]["state"]),
            "校验回执与原始 A 或本次切点不符")
    sr.assert_pair(a, g, t)
    n = g["step"]
    require(t < n <= 250 and n == len(g["rows"]) and g["length"] == 50
            and g["steps_sub"] == min(n - t, 50) and (g["success"] or n == 250)
            and len(g["blocks"]) == (n + 4) // 5, "终局或短令时长异常")
    for k, row in enumerate(g["rows"], 1):
        require(row["step"] == k and (row["stage"] and row["target"]) == (k == n and g["success"]),
                "原生目标或终止步异常")
    for k, b in zip(range(0, n, 5), g["blocks"]):
        expect = sr.NEXT[1] if t <= k < t + 50 else cfg.main_command
        require(b["step"] == k and b["prompt"] == expect, f"第 {k} 步指令错误")
    return dict(init=a["init"], seed=SEED, cut=t, step=n, success=g["success"], source="new",
                closed_at_cut=a["rows"][t - 1]["stage"],
                stable_at_cut=all(v["stage"] for v in a["rows"][t - 5:t]))


def main():
    sm, sr, cfg, archive = load()
    jobs = validate(sm.s._read(HERE / "decisions.json"), archive)
    model = None
    for i, t in jobs.items():
        a, _ = archive[i]
        path = HERE / "detail" / f"{i:02d}.json"
        final = HERE / "result" / f"{i:02d}.json"
        if not path.exists():
            require(not final.exists(), "已有摘要，缺少轨迹，停止自动重跑")
            if model is None:
                gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
                require(gpu.isdecimal() and os.environ.get("MUJOCO_EGL_DEVICE_ID") == gpu,
                        "外层须明确指定同一张计算和渲染卡")
                model = sm.build(1)
                import warm
                warm.check(model,cfg,archive,sm.s,HERE)
            print("续跑", i, t, flush=True)
            detail = checked_rollout(sr, cfg, model, a, t)
            verify(sr, cfg, a, t, detail)
            sm.s._atomic(path, detail)
        result = verify(sr, cfg, a, t, sm.s._read(path))
        sm.s._atomic(final, dict(result, detail_sha256=sha(path)))
        print("完成", result, flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    os.environ.update(OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",MKL_NUM_THREADS="2")
    with (HERE / ".branches.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
