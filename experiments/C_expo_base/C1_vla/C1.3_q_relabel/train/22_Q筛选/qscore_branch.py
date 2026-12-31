"""按原初态重放，核对 184 个分支点的模拟器和双视角指纹，审计 552 + 90 对。
只有训练评分已锁定才读取分支结果。检验终点是五步后由冻结 SFT 接管的闭环表现。
"""
import collections
from contextlib import closing
import fcntl
import hashlib
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np

from qscore import (ALT, BRANCH, BRANCH_SHA, EPS, PLAN, PLAN_SHA, ROOT, RUN,
                    SEED, SOURCE, Scorer, check, episode, logs, manifest, read_step,
                    rho, sha, stable, write)

ORIG_SHA = "f463f721d77f368a1d9e9f1dd835b6fac3f14f758249ff5dc2737e084b3ddffe"
BOOT = 5000


def digest(*args):
    h = hashlib.sha256()
    for x in args:
        h.update(np.ascontiguousarray(x).tobytes())
    return h.hexdigest()


def fingerprint(env, obs):
    sim = env._sim.sim
    d = sim.data._data
    return digest(sim.get_state().flatten(), d.ctrl, d.qacc_warmstart, d.mocap_pos, d.mocap_quat,
                  obs["image"], obs["wrist_image"], obs["state"])


def overlap(plan, orig):
    """只读比对初态、长度相同的完整成功轨迹，防止把采集源不同当成未见过。"""
    source, alt = logs(RUN), logs(ALT)
    candidates = []
    for j in sorted({x["j"] for x in plan}):
        e = source[j]
        for k, f in alt.items():
            if f["success"] and (e["init_id"], e["steps"]) == (f["init_id"], f["steps"]):
                _, actions = episode(ALT, f)
                record = dict(episode=j, alt_episode=k, original=sha(orig[f"a{j}"]), alt=sha(actions))
                record["same"] = record["original"] == record["alt"]
                candidates.append(record)
    return candidates


def source_pair(row, rep):
    j, t = row["j"], row["t"]
    path = BRANCH / "pairs" / f"{j:02d}-{t:03d}-{rep:02d}.json"
    data = path.read_bytes()
    p = json.loads(data)
    a, b = p["logged"], p["sft"]
    check((p["j"], p["t"], p["rep"]) == (j, t, rep), path)
    check(a["seed"] == b["seed"] == 202612160+j*100000+t*100+rep, path)
    check(a["start"] == b["start"] and a["pose"] == b["pose"], path)
    common = min(len(a["keys"]), len(b["keys"]))
    check(a["keys"][0] is None and b["keys"][0] is not None and a["keys"][1:common] == b["keys"][1:common], path)
    for arm in (a, b):
        check(t+5 <= arm["end"] <= 200 and (arm["success"] or arm["end"] == 200), path)
        check(len(arm["hashes"]) == len(arm["keys"]) == (arm["end"] - t + 4) // 5, path)
        check(arm["success"] == (arm["inside"] and arm["closed"]), path)
        x = np.asarray(arm["initial"], dtype="<f4")
        check(x.shape == (5,7) and np.isfinite(x).all() and np.max(np.abs(x)) <= 1, path)
        check(sha(x) == arm["hashes"][0], path)
    return p, sha(data)


def compare(s, obs, row, acts, stage, in_train, matches):
    from expo_ft.agents.alg.batch_utils import extract_critic_fields
    j, t = row["j"], row["t"]
    pairs = [source_pair(row, rep) for rep in range(18 if row["anchor"] else 3)]
    logged = acts[t:t+5]
    for p, _ in pairs:
        check(p["logged"]["start"] == matches["start"] and p["logged"]["pose"] == matches["pose"], (j, t, "指纹"))
        np.testing.assert_array_equal(np.asarray(p["logged"]["initial"], dtype="<f4"), logged)
    alternatives = [np.asarray(p["sft"]["initial"], dtype="<f4") for p,_ in pairs]
    x = s.actor.process_raw_inputs(dict(obs), 7, 224)
    x = extract_critic_fields(x, 32, 32, s.agent.critic_camera_keys)
    # 每组三对独立求值，主分析不会因某六块还有加测而改变批量。
    output = []
    for k in range(0, len(pairs), 3):
        blocks = np.stack([logged]+alternatives[k:k+3])
        values = s.normalize(obs, blocks, x if k == 0 else None)
        q, heads = s.evaluate(x, values)
        qe = np.average(np.sort(heads, axis=0)[:9], axis=0, weights=np.arange(9,0,-1))
        for idx, (p, src) in enumerate(pairs[k:k+3],1):
            a, b = p["logged"], p["sft"]
            def ret(arm):
                return float(arm["success"]) * (.99 ** (arm["end"]-t-1))
            dq = float(q[idx]-q[0])
            output.append(dict(episode=j, start=t, init=row["init"], phase=stage, old_phase=row["phase"],
                in_train=in_train, rep=p["rep"], seed=b["seed"], pair_sha=src,
                match_original_images=matches["images"], fingerprint=matches["start"],
                q_recorded=float(q[0]), q_alternative=float(q[idx]), delta_q=dq, delta_expected=float(qe[idx]-qe[0]),
                delta_heads=(heads[:,idx]-heads[:,0]).tolist(), delta_return=ret(b)-ret(a),
                recorded_success=bool(a["success"]), alternative_success=bool(b["success"]),
                delta_success=int(b["success"])-int(a["success"]), both=bool(a["success"] and b["success"]),
                recorded_end=a["end"], alternative_end=b["end"], delta_end=b["end"]-a["end"],
                recorded_in=a["first_in"], alternative_in=b["first_in"], original_hash=a["hashes"][0],
                alternative_hash=b["hashes"][0]))
    return output


def replay(s, j, group, orig, split):
    from expo_ft.env.libero_pro_adapter import LiberoProEnv
    task = SimpleNamespace(**json.loads((SOURCE/"baseline-180/task.json").read_text())["tasks"][0])
    task.fsdp_devices = 1
    task.infer_gpu = task.render_gpu = 0
    task.image_size, task.control_hz = 256, 20
    check(task.train_max_episode_steps == 200 and task.task_id == 5, "任务不符")
    e = s.log[j]
    states, actions = orig[f"s{j}"], orig[f"a{j}"]
    by_t = {x["t"]:x for x in group}
    check(len(by_t) == len(group) and len(actions) == len(states) == e["steps"], j)
    check(all(x["init"] == e["init_id"] and x["sha"] == sha(actions) and x["t"] % 5 == 0
              and x["t"]+5 <= len(actions) for x in group), j)
    out = []
    with closing(LiberoProEnv(task, split="train", seed=41+j)) as env:
        obs = env.reset(init_id=e["init_id"])
        check(obs["prompt"] == s.prompt, j)
        for t in range(max(by_t)+1):
            np.testing.assert_array_equal(obs["state"], states[t])
            if t in by_t:
                d = env._sim.env.sim.data
                matches = dict(start=fingerprint(env,obs), pose=digest(d.qpos,d.qvel))
                start = e["step"] - e["steps"] + t + 1
                raw = read_step(RUN, start)[0]
                np.testing.assert_array_equal(raw["state"], obs["state"])
                matches["images"] = all(np.array_equal(raw[k], obs[k]) for k in ("image","wrist_image"))
                block = np.stack([read_step(RUN, start+i, False)[1] for i in range(5)])
                np.testing.assert_array_equal(actions[t:t+5], block)
                stage = int(np.searchsorted(split["online_edges"][str(j)], t, side="right"))
                out += compare(s, obs, by_t[t], actions, stage, j in split["train_online"], matches)
            if t < max(by_t):
                obs, _, done, truncated = env.step(actions[t])
                check(not done and not truncated, (j,t))
    return out


def summary(rows, field="delta_q"):
    """先在每块内平均，再按初态抽簇，保留重复初态所含块数。"""
    byblock = collections.defaultdict(list)
    for r in rows:
        byblock[(r["episode"], r["start"])].append(r)
    layouts = sorted({r["init"] for r in rows})
    rng = np.random.default_rng(SEED)
    w = rng.multinomial(len(layouts), np.repeat(1./len(layouts), len(layouts)), size=BOOT)
    def estimate(get):
        sums = np.zeros(len(layouts))
        counts = np.zeros(len(layouts))
        total = []
        means = []
        for group in byblock.values():
            values = [v for r in group if (v := get(r)) is not None]
            if not values:
                continue
            i = layouts.index(group[0]["init"])
            sums[i] += np.mean(values)
            counts[i] += 1
            means.append(float(np.mean(values)))
            total.extend(values)
        if not total:
            return dict(pairs=0, blocks=0, estimate=None, ci95=None)
        den = w @ counts
        ok = den > 0
        vals = (w @ sums)[ok] / den[ok]
        active = int(np.sum(counts > 0))
        return dict(pairs=len(total), blocks=len(means), clusters=active, estimate=float(np.mean(means)),
                    pair_weighted=float(np.mean(total)),
                    ci95=np.quantile(vals,[.025,.975]).tolist() if active >= 2 else None,
                    usable_draws=len(vals))
    def hit(r, key):
        return int(r[key]*r[field] > 0) if r[key] != 0 and abs(r[field]) > EPS else None
    def score(r):
        if not r["delta_success"]:
            return None
        return .5 if abs(r[field]) <= EPS else hit(r, "delta_success")
    return dict(blocks=len(byblock), pairs=len(rows), clusters=len(layouts),
                alternative_only=sum(r["delta_success"] == 1 for r in rows),
                recorded_only=sum(r["delta_success"] == -1 for r in rows),
                discordant=sum(bool(r["delta_success"]) for r in rows),
                both_success=sum(r["both"] for r in rows),
                both_failed=sum(not r["alternative_success"] and not r["recorded_success"] for r in rows),
                tie_q=sum(abs(r[field]) <= EPS for r in rows),
                discordant_tie_q=sum(abs(r[field]) <= EPS and bool(r["delta_success"]) for r in rows),
                correct_discordant=sum(hit(r, "delta_success") == 1 for r in rows),
                direction_discordant=estimate(lambda r: hit(r,"delta_success")),
                direction_tie_half=estimate(score),
                direction_discounted=estimate(lambda r: hit(r,"delta_return")),
                completion_delta_if_both=estimate(lambda r: r["delta_end"] if r["both"] else None),
                speed_hit_if_both=estimate(lambda r: hit(r,"delta_return") if r["both"] else None),
                alternative_higher_q=estimate(lambda r: int(r[field]>0) if abs(r[field])>EPS else None),
                success_diff=estimate(lambda r: r["delta_success"]),
                discounted_diff=estimate(lambda r: r["delta_return"]),
                mean_q_diff=estimate(lambda r: r[field]),
                block_spearman=rho([np.mean([x[field] for x in a]) for a in byblock.values()],
                                   [np.mean([x["delta_return"] for x in a]) for a in byblock.values()]))


def run(s):
    begin = time.monotonic()
    train_sha = sha((ROOT/"qscore.json").read_bytes())
    audit = json.loads((ROOT/"qscore_audit.json").read_bytes())
    check(audit["blocks_sha"] == train_sha and audit["contract"] == s.contract, "请先锁定训练评分")
    split = manifest(PLAN, PLAN_SHA)["split"]
    plan = manifest(BRANCH/"plan.json", BRANCH_SHA)
    check(sha((BRANCH/"original.npz").read_bytes()) == ORIG_SHA, "原始分支数据已变")
    orig = dict(np.load(BRANCH/"original.npz", allow_pickle=False))
    groups = collections.defaultdict(list)
    for r in plan:
        groups[r["j"]].append(r)
    check(len(groups) == 27 and len(plan) == 184 and sum(r["anchor"] for r in plan) == 6, "分支覆盖不符")
    code = sha(Path(__file__).read_bytes())
    pairs = []
    for j, group in sorted(groups.items()):
        path = s.cache / f"branch-{code[:10]}-{j:03d}.json"
        if not path.exists():
            write(path, dict(contract=s.contract, branch_sha=code, rows=replay(s, j, group, orig, split)))
        rec = json.loads(path.read_bytes())
        check(rec["contract"] == s.contract and rec["branch_sha"] == code, path)
        pairs.extend(rec["rows"])
        print("分支轨迹", j, "累计配对", len(pairs), "用时", round(time.monotonic()-begin,2), flush=True)
    a = [r for r in pairs if r["rep"] < 3]
    b = [r for r in pairs if r["rep"] >= 3]
    check((len(a),len(b)) == (552,90) and len({(r["episode"], r["start"], r["rep"]) for r in pairs}) == 642, "分支数")
    candidates = overlap(plan, orig)
    report = dict(main=summary(a), extra=summary(b), sensitivity_all_head_pairs=summary(a,"delta_expected"),
                  phases={str(k):summary(part) for k in range(4) if (part := [r for r in a if r["phase"] == k])},
                  train_only=summary([r for r in a if r["in_train"]]),
                  other=summary([r for r in a if not r["in_train"]]),
                  overlap_candidates=candidates, overlap_trajectories=sum(x["same"] for x in candidates),
                  matching_original_images=sum(r["match_original_images"] for r in pairs), exact_fingerprints=len(pairs),
                  train_sha=train_sha, pair_sha=sha(stable(pairs)), contract=s.contract, source_plan=BRANCH_SHA,
                  script_sha=code, seed=SEED, cluster_bootstrap=BOOT, eps=EPS,
                  note="Q差与回报差均为替代减记录。成功回报为 0.99^(末步-起点-1)。完成用时差为负表示替代更快。方向命中排除预测近并列和结果并列，主估计按有合格配对的块等权，附按配对等权。这是冻结 SFT 接管的执行检验。")
    write(ROOT/"qscore_pairs.json", pairs)
    write(ROOT/"qscore_branch.json", report)
    print("分支结果", report["main"], flush=True)


if __name__ == "__main__":
    with open(ROOT / ".qscore.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(Scorer())
