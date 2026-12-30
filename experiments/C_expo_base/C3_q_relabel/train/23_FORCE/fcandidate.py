"""任务 5 冻结 SFT 候选重生与验收。旧目录只读，未通过的产物不能供训练使用。

先运行 --stage audit（CPU），再通过授权队列执行 --stage pilot 和 --stage full。
32 个抽检起点来自训练集的严格边界，四个阶段分别固定八个。全量独立重算。
"""

from __future__ import annotations

import argparse
import collections
import fcntl
import hashlib
import importlib.util
import io
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OLD = Path("/trisol/output/rsi-task5-q72-1217")
PLAN = "75985fed62e641a9ecc85218fc65a79ba1d894c217562d6ef767edba9db430d0"
SCORE = "c6e0295bec3c82e12b1ee12603289b02a1844f09571c037edd88cf42435ad4d2"
CONTRACT = "81c3c1332a474ac77485e5688b4a2133d3ac5b73197dc71914ffd712f43de875"
NORM = "b3a44bb2810436fb62917decaea58bd4d9110255df527dea21e8fd40c960bd84"
NORM_PATH = Path(
    "/trisol/output/rsi-task2-sol-1209/assets/official/assets/physical-intelligence/libero/norm_stats.json"
)
LOCKED = {"plan_sha": PLAN, "contract_sha": CONTRACT, "score_sha": SCORE}
SCRIPT = Path(__file__).resolve()
Q_TOL = 2e-5
SHAPES = {
    "rows": (),
    "actions": (4, 10, 7),
    "observed": (5, 7),
    "q": (5,),
    "clipped": (4, 10, 7),
    "unclipped": (4, 10, 7),
    "sft": (4, 10, 7),
    "recorded_raw": (5, 7),
    "state": (32,),
    "key": (2,),
    "q_recomputed": (9,),
    "heads": (10, 9),
}


class Difference(ValueError):
    def __init__(self, message, details=None):
        super().__init__(message)
        self.details = details


def check(ok, msg):
    if not ok:
        raise Difference(str(msg))


def sha(b):
    return hashlib.sha256(b).hexdigest()


def freeze(a):
    return json.dumps(
        a, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode()


def read(p, digest=None):
    b = p.read_bytes()
    if digest is not None:
        check(sha(b) == digest, f"源文件发生变化 {p}")
    return json.loads(b)


def publish(p, b):
    if p.exists():
        check(not p.is_symlink() and p.read_bytes() == b, f"已有不同文件，禁止覆盖 {p}")
        return
    t = p.with_name(f".{p.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        with t.open("xb") as f:
            f.write(b)
            f.flush()
            os.fsync(f.fileno())
        os.link(t, p)
    finally:
        t.unlink(missing_ok=True)


def old_module():
    # 以绝对路径私有导入，绝不调用原入口或锁；阻止写入来源 __pycache__。
    contract = read(OLD / "qscore_contract.json", CONTRACT)
    path = OLD / "qscore.py"
    check(sha(path.read_bytes()) == contract["scorer_sha"], "旧评分代码变化")
    spec = importlib.util.spec_from_file_location("_force_reference_qscore", path)
    mod = importlib.util.module_from_spec(spec)
    old = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = old
    mod.PLAN = OLD / "plan.json"
    return mod


def new_scorer(root=ROOT):
    """同一初始化、归一化、critic 与噪声。所有潜在写路径均位于隔离工作区。"""
    root = Path(root).resolve()
    check(root != OLD and OLD not in root.parents, "不得写入 Q72")
    mod = old_module()
    check(sha(NORM_PATH.read_bytes()) == NORM, "归一化参数变化")
    work = root / "candidates" / "runtime" / f"worker-{os.getpid()}"
    check(work.resolve() == work, "工作目录不能是链接")
    work.mkdir(parents=True, exist_ok=True)
    mod.ROOT = work

    def compare_contract(path, obj):
        check(
            path == work / "qscore_contract.json" and sha(mod.stable(obj)) == CONTRACT,
            "新初始化所得评分合同不同，拒绝写入或继续",
        )

    mod.write = compare_contract
    os.environ["RSI_RENDER_REPORT"] = str(work / "egl.json")
    scorer = mod.Scorer()
    check(
        scorer.contract == CONTRACT and scorer.idx.tolist() == [9, 1], "固定 Q 头不符"
    )
    return scorer


def policy(scores, tau):
    q = np.asarray(scores, dtype=np.float64)
    check(
        q.shape == (5,) and np.isfinite(q).all() and np.isfinite(tau) and tau > 0,
        "分数或温度错误",
    )
    candidates = q[1:]
    m = candidates.mean()
    w = np.where(candidates >= m, np.exp((candidates - candidates.max()) / tau), 0.0)
    return bool(q[0] < m), int(candidates.argmax()), w / w.sum()


def setup(root):
    manifest = (root / "manifest.json").read_bytes()
    m = json.loads(manifest)
    check(all(m[k] == v for k, v in LOCKED.items()), "本轮数据版本与 Q72 来源不一致")
    old = read(OLD / "qscore.json", SCORE)
    meta = read(OLD / "qscore_contract.json", CONTRACT)
    check(
        meta["heads"] == [9, 1]
        and meta["primary"] == "main"
        and meta["aggregation"] == "min"
        and meta["seed"] == 20261217
        and meta["sources"]["main"]["path"].endswith(
            "/baseline-frozen-vla-180/runs/baseline/checkpoints/30551"
        ),
        "主评分来源不符",
    )
    plan = read(OLD / "plan.json", PLAN)
    by_row = {b["row"]: b for b in m["blocks"]}
    check(len(by_row) == len(m["blocks"]) == len(old) == 435, "训练边界数量不符")
    draws = np.asarray(plan["draws"]["E2"], np.int32).reshape(520, 65)
    freq = collections.Counter(draws[:130].ravel())
    split = plan["split"]
    ranges = dict(
        zip(split["train_online"], split["ranges"]["train_online"], strict=True)
    )
    observed = []
    for z in old:
        b = by_row[z["row"]]
        check(all(b.get(k) == v for k, v in z.items()), "主清单覆盖了原评分字段")
        lo, hi = ranges[z["episode"]]
        row = z["row"]
        check(
            row == lo + z["start"]
            and z["start"] % 5 == 0
            and 0 <= z["start"]
            and row + 5 <= hi
            and z["remaining"] == hi - row
            and z["valid"]
            and b["exposure"] == freq[row]
            and all(row + 5 <= a or row >= bhi for a, bhi in split["val_ranges"]),
            f"回放位置不符 {row}",
        )
        gate, top, w = policy([z["q"], *z["ref_q"]], m["tau"])
        check(
            b["gate"] == gate
            and b["top"] == top
            and np.allclose(b["weights"], w, rtol=1e-8, atol=1e-10),
            f"候选门控、顺序或温度变化 {row}",
        )
        if gate and b["exposure"]:
            observed.append(np.std(z["ref_q"], ddof=0))
    check(
        len(observed) == 137 and abs(np.median(observed) - m["tau"]) < 1e-12,
        "温度或门控交集异常",
    )
    return m, sha(manifest), old


def pilot(m):
    # 先覆盖符合门控的实抽边界。每阶段保留两个未通过门的实抽边界作反例。
    rng = np.random.default_rng(20261218)
    out = []
    for stage in range(4):
        for g, n in [(True, 6), (False, 2)]:
            pool = sorted(
                (
                    b
                    for b in m["blocks"]
                    if b["phase"] == stage and b["gate"] == g and b["exposure"]
                ),
                key=lambda b: b["row"],
            )
            check(len(pool) >= n, f"第{stage}阶段符合门控={g}的实抽边界不足")
            out.extend(pool[i] for i in rng.choice(len(pool), n, replace=False))
    return out


def source_row(z):
    j, t = z["episode"], z["start"]
    p = OLD / "qscore_cache" / f"{j:03d}-{t:03d}.json"
    data = p.read_bytes()
    rec = json.loads(data)
    check(
        rec["row"] == z and rec["contract"] == CONTRACT and len(rec["key"]) == 2,
        "缓存版本或评分行不符",
    )
    values = np.asarray(rec["normalized"], np.float32)
    raw = np.asarray(rec["raw"], np.float32)
    scores = np.asarray(rec["scores"]["main"]["q"], np.float64)
    heads = np.asarray(rec["scores"]["main"]["heads"], np.float64)
    check(
        values.shape == (9, 5, 7)
        and raw.shape == (5, 7)
        and scores.shape == (9,)
        and heads.shape == (10, 9),
        "旧缓存张量结构错误",
    )
    check(
        np.isfinite(values).all()
        and np.isfinite(scores).all()
        and np.isfinite(heads).all(),
        "旧缓存非有限值",
    )
    check(
        sha(raw.tobytes()) == z["action_sha"]
        and np.array_equal(scores[:5], [z["q"], *z["ref_q"]])
        and np.allclose(scores, heads[[9, 1]].min(axis=0), atol=Q_TOL, rtol=Q_TOL),
        "旧缓存动作或评分与主合同不一致",
    )
    return rec, sha(data)


def audit_source(mod, z, rec):
    # 不使用 CUDA。逐行检查最早写入的原始成功回放字节及本局边界。
    row = z["row"]
    idx = row - 5399 + 1
    obs, a, _, _ = mod.read_step(mod.RUN, idx)
    block = np.stack(
        [a] + [mod.read_step(mod.RUN, k, False)[1] for k in range(idx + 1, idx + 5)]
    )
    check(
        np.array_equal(block, np.asarray(rec["raw"], np.float32)),
        f"真实动作与原评分记录错位 {row}",
    )
    return {k: mod.sha(obs[k]) for k in ("image", "wrist_image", "state")}


def regenerate(s, z, rec, tau):
    import jax

    row = z["row"]
    j, t = z["episode"], z["start"]
    obs, history, x = s.context(j, t)
    key = jax.random.fold_in(jax.random.fold_in(s.key, j), t)
    state = np.asarray(x["critic_states"])
    obs_sha = sha(np.asarray(x["critic_obs"]).tobytes())
    state_sha = sha(state.tobytes())
    check(
        obs_sha == rec["obs_sha"]
        and state_sha == rec["state_sha"]
        and state.shape == (1, 32),
        f"处理后的状态或双相机不符 {row}",
    )
    check(
        np.array_equal(history, rec["raw"]) and np.asarray(key).tolist() == rec["key"],
        f"历史动作或噪声键不符 {row}",
    )
    candidate, _ = s.actor.sample_actions(x, s.state, key, train=False, num_samples=4)
    check(candidate.shape == (4, 10, 7), "重生的候选必须为 4×10×7")
    raw = (
        s.actor.process_transformed_outputs(candidate)
        .reshape(4, 10, 7)
        .astype(np.float32)
    )
    clipped = np.clip(raw, -1, 1)
    # 首先严格重现旧评分的 5 步规范和 9 路输入。训练动作单独用完整 10 步规范处理。
    normalized = s.normalize(obs, np.concatenate((history[None], clipped[:, :5])), x)
    actions = []
    for a in clipped:
        sample = s.replay._preprocess_single_transition(
            dict(obs, actions=a.copy(), rewards=0.0, masks=1.0, dones=False)
        )
        actions.append(sample["actions"][:, :7])
        np.testing.assert_allclose(sample["state"], state[0], rtol=0, atol=2e-6)
    actions = np.stack(actions).astype(np.float32)
    check(
        actions.shape == (4, 10, 7) and np.array_equal(actions[:, :5], normalized[1:]),
        "回放十步预处理不等价于原五步",
    )
    values = np.concatenate((normalized, np.asarray(candidate[:, :5])))
    q, heads = s.evaluate(x, values, "main")
    old = np.asarray(rec["normalized"], np.float32)
    old_raw = np.asarray(rec["sft_raw"], np.float32)
    old_q = np.asarray(rec["scores"]["main"]["q"], np.float64)
    old_gate, old_top, old_weights = policy(old_q[:5], tau)
    gate, top, weights = policy(q[:5], tau)
    report = {
        "obs_sha": obs_sha,
        "state_sha": state_sha,
        "key": rec["key"],
        "history_exact": np.array_equal(old[0], values[0]),
        "raw_exact": np.array_equal(raw[:, :5], old_raw),
        "preclip_exact": np.array_equal(values[5:], old[5:]),
        "normalized_exact": np.array_equal(old[1:5], values[1:5]),
        "max_abs_action": float(np.max(np.abs(old - values))),
        "max_abs_raw": float(np.max(np.abs(raw[:, :5] - old_raw))),
        "max_abs_q": float(np.max(np.abs(q - old_q))),
        "q_close": bool(np.allclose(q, old_q, atol=Q_TOL, rtol=Q_TOL)),
        "rank_exact": np.array_equal(
            np.argsort(-q[1:5], kind="stable"), np.argsort(-old_q[1:5], kind="stable")
        ),
        "gate_exact": old_gate == gate,
        "top_exact": old_top == top,
        "support_exact": np.array_equal(weights > 0, old_weights > 0),
        "max_abs_weight": float(np.max(np.abs(weights - old_weights))),
        "clip_prefix": int((raw[:, :5] != clipped[:, :5]).sum()),
        "clip_all": int((raw != clipped).sum()),
    }
    bad = [
        k
        for k, v in report.items()
        if (k.endswith("_exact") or k == "q_close") and not v
    ]
    if bad:
        raise Difference(f"边界 {row} 重生未通过 {bad}", report)
    return report, {
        "rows": row,
        "actions": actions,
        "observed": normalized[0],
        "q": old_q[:5],
        "clipped": clipped,
        "unclipped": raw,
        "sft": np.asarray(candidate),
        "recorded_raw": history,
        "state": state[0],
        "key": np.asarray(key),
        "q_recomputed": q,
        "heads": heads,
    }


def npz_bytes(rows):
    buf = io.BytesIO()
    np.savez_compressed(
        buf,
        **{
            k: np.asarray(
                [a[k] for a in rows],
                dtype=np.int32
                if k == "rows"
                else np.uint32
                if k == "key"
                else np.float32,
            )
            for k in SHAPES
        },
    )
    return buf.getvalue()


def locations(root, stage):
    folder = root / "candidates"
    if stage == "full":
        return root / "candidates.json", root / "candidates.npz"
    return folder / (stage + ".json"), folder / (stage + ".npz")


def sources(m, old, mod, rows):
    log = mod.logs(mod.RUN)
    _, generated = mod.train_plan(read(OLD / "plan.json", PLAN)["split"], log)
    check(
        len(generated) == len(old) == 435
        and all(
            all(record[k] == v for k, v in expected.items())
            for expected, record in zip(generated, old, strict=True)
        ),
        "训练回放与评分状态错位",
    )
    old_by_row = {z["row"]: z for z in old}
    for b in rows:
        z = old_by_row[b["row"]]
        rec, cache_sha = source_row(z)
        check(
            cache_sha == m["cache_sha"][f"{z['episode']:03d}-{z['start']:03d}.json"]
            and all(rec[k] == b[k] for k in ("key", "obs_sha", "state_sha")),
            "缓存键、状态指纹或来源变化",
        )
        yield z, rec, cache_sha


def validate_arrays(arrays, rows):
    check(set(arrays) == set(SHAPES), "缺少候选数据")
    for k, shape in SHAPES.items():
        a = arrays[k]
        dt = np.int32 if k == "rows" else np.uint32 if k == "key" else np.float32
        check(
            a.shape == (len(rows), *shape) and a.dtype == dt and np.isfinite(a).all(),
            f"候选数据错误 {k}",
        )
    check(np.array_equal(arrays["rows"], [b["row"] for b in rows]), "候选起点顺序错误")
    check(np.array_equal(arrays["key"], [b["key"] for b in rows]), "随机键错位")
    check(
        np.array_equal(arrays["q"], [[b["q"], *b["ref_q"]] for b in rows]),
        "原始 Q 数值变化",
    )
    check(
        np.array_equal(arrays["clipped"], np.clip(arrays["unclipped"], -1, 1)),
        "原始候选未按环境裁剪",
    )
    check(
        np.allclose(arrays["q_recomputed"][:, :5], arrays["q"], atol=Q_TOL, rtol=Q_TOL),
        "重算 Q 超出登记误差",
    )
    check(
        np.allclose(
            arrays["q_recomputed"],
            arrays["heads"][:, [9, 1]].min(axis=1),
            atol=Q_TOL,
            rtol=Q_TOL,
        ),
        "双头聚合不符",
    )
    for i, b in enumerate(rows):
        check(
            sha(arrays["recorded_raw"][i].tobytes()) == b["action_sha"],
            "录制动作指纹错位",
        )
        check(sha(arrays["state"][i].tobytes()) == b["state_sha"], "本体状态指纹错位")


def load_stage(root, stage, rows, manifest_sha, tau):
    report, path = locations(root, stage)
    stamp = read(report)
    check(
        stamp["passed"] is True
        and stamp["stage"] == stage
        and stamp["n"] == len(rows)
        and stamp["rows"] == [b["row"] for b in rows]
        and stamp["tau"] == tau
        and stamp["manifest_sha"] == manifest_sha
        and stamp["script_sha"] == sha(SCRIPT.read_bytes())
        and all(stamp[k] == v for k, v in LOCKED.items()),
        "候选验收或版本不符",
    )
    if stage == "audit":
        return {}
    blob = path.read_bytes()
    check(sha(blob) == stamp["npz_sha"], "候选存档散列不符")
    with np.load(io.BytesIO(blob), allow_pickle=False) as data:
        arrays = {k: data[k] for k in data.files}
    validate_arrays(arrays, rows)
    return arrays


def load_candidates(root=ROOT):
    """只接收完整验收且未修改的十步候选，返回从全局回放行号到候选的映射。"""
    root = Path(root).resolve()
    m, digest, _ = setup(root)
    blocks = m["blocks"]
    data = load_stage(root, "full", blocks, digest, m["tau"])
    bank = {}
    for i, b in enumerate(blocks):
        bank[b["row"]] = dict(
            b,
            normalized=data["actions"][i],
            clipped=data["clipped"][i],
            recorded=data["observed"][i],
            recorded_raw=data["recorded_raw"][i],
            state=data["state"][i],
            q=data["q"][i].astype(np.float64),
            weights=np.asarray(b["weights"], np.float64),
        )
    return bank


def execute(stage, root):
    start = time.monotonic()
    out, path = locations(root, stage)
    current = None
    checks = []
    try:
        m, manifest_sha, old = setup(root)
        rows = pilot(m) if stage == "pilot" else m["blocks"]
        if out.exists():
            load_stage(root, stage, rows, manifest_sha, m["tau"])
            print("验收产物已核对，不重复执行", stage, flush=True)
            return
        if stage == "full":
            pilot_data = load_stage(root, "pilot", pilot(m), manifest_sha, m["tau"])
        mod = old_module()
        scorer = None if stage == "audit" else new_scorer(root)
        records = []
        for z, rec, digest in sources(m, old, mod, rows):
            current = z["row"]
            entry = {
                "row": current,
                "phase": z["phase"],
                "episode": z["episode"],
                "start": z["start"],
                "cache_sha": digest,
            }
            if scorer is None:
                entry["input"] = audit_source(mod, z, rec)
            else:
                report, data = regenerate(scorer, z, rec, m["tau"])
                entry.update(report)
                records.append(data)
            checks.append(entry)
            if len(checks) % 32 == 0:
                print(
                    stage,
                    len(checks),
                    "/",
                    len(rows),
                    round(time.monotonic() - start, 2),
                    flush=True,
                )
        check(len(checks) == len(rows), "重生数量不符")
        summary = {
            "分阶段数": [sum(x["phase"] == i for x in rows) for i in range(4)],
            "实抽门控边界数": sum(int(x["gate"] and x["exposure"] > 0) for x in rows),
        }
        stamp = dict(
            **LOCKED,
            stage=stage,
            n=len(rows),
            rows=[x["row"] for x in rows],
            checks=checks,
            manifest_sha=manifest_sha,
            script_sha=sha(SCRIPT.read_bytes()),
            norm_sha=sha(NORM_PATH.read_bytes()),
            tau=m["tau"],
            passed=True,
            summary=summary,
        )
        check(stamp["norm_sha"] == NORM, "归一化参数变化")
        if scorer is not None:
            blob = npz_bytes(records)
            with np.load(io.BytesIO(blob), allow_pickle=False) as f:
                arrays = {k: f[k] for k in f.files}
            validate_arrays(arrays, rows)
            if stage == "full":
                index = {int(row): i for i, row in enumerate(arrays["rows"])}
                idx = [index[int(row)] for row in pilot_data["rows"]]
                # 后五步无 Q 排序含义，但必须属于同一候选，禁止拼接或默默更换。
                for k in (
                    "actions",
                    "observed",
                    "clipped",
                    "sft",
                    "recorded_raw",
                    "state",
                    "key",
                ):
                    check(
                        np.array_equal(pilot_data[k], arrays[k][idx]),
                        "两次独立进程的32块完整重生不一致 " + k,
                    )
                stamp["pilot_sha"] = sha(locations(root, "pilot")[0].read_bytes())
            stamp["npz_sha"] = sha(blob)
            summary.update(
                {
                    "首五步精确一致": all(
                        x["normalized_exact"] and x["raw_exact"] and x["preclip_exact"]
                        for x in checks
                    ),
                    "Q最大绝对差": max(x["max_abs_q"] for x in checks),
                    "门控变化数": sum(not x["gate_exact"] for x in checks),
                    "最高候选变化数": sum(not x["top_exact"] for x in checks),
                    "权重最大绝对差": max(x["max_abs_weight"] for x in checks),
                    "前五步裁剪率": sum(x["clip_prefix"] for x in checks)
                    / (len(checks) * 4 * 5 * 7),
                    "完整十步裁剪率": sum(x["clip_all"] for x in checks)
                    / (len(checks) * 4 * 10 * 7),
                    "Q数值容差": {"绝对": Q_TOL, "相对": Q_TOL},
                    "说明": "沿用登记的原始分数、候选顺序与权重。额外五步仅供同候选流匹配前向，不作为执行价值证据。",
                }
            )
            publish(path, blob)
        stamp["elapsed"] = round(time.monotonic() - start, 3)
        check(
            sha((root / "manifest.json").read_bytes()) == manifest_sha,
            "重生期间登记发生变化",
        )
        publish(out, freeze(stamp))
        print("通过", stage, summary, stamp["elapsed"], flush=True)
    except Exception as exc:
        failure = {
            "passed": False,
            "stage": stage,
            "row": current,
            "checks": checks,
            "script_sha": sha(SCRIPT.read_bytes()),
            "elapsed": round(time.monotonic() - start, 3),
            "reason": str(exc)[:600],
            "details": getattr(exc, "details", None),
            "line": traceback.extract_tb(exc.__traceback__)[-1].lineno,
        }
        publish(
            root / "candidates" / f"{stage}-{time.time_ns()}.failed.json",
            freeze(failure),
        )
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=["audit", "pilot", "full"], required=True)
    args = p.parse_args()
    os.umask(0o077)
    sys.dont_write_bytecode = True
    sub = ROOT / "candidates"
    check(
        not sub.is_symlink() and ROOT != OLD and OLD not in ROOT.parents,
        "候选输出目录不符",
    )
    sub.mkdir(exist_ok=True)
    with (sub / "candidate.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(args.stage, ROOT)


if __name__ == "__main__":
    main()
