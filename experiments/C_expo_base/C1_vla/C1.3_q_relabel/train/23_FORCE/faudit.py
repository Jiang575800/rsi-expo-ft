"""只读锁定旧数据，在新目录冻结 FORCE 独立边界状态、温度、候选与抽样协议。"""

from pathlib import Path
import os, sys, hashlib, time, json, itertools, collections, datetime, statistics
import numpy as np

R = Path(__file__).resolve().parent
Q = R.parent / "rsi-task5-q72-1217"
sys.path.insert(0, str(Q))
import qmask, qscore


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def get(p):
    return json.loads(p.read_bytes())


def need(v, m):
    if not v:
        raise ValueError(m)


def freeze(p, obj):
    b = (
        json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2)
        + "\n"
    ).encode()
    if p.exists():
        need(p.read_bytes() == b, "已存在不同记录 " + p.name)
        return
    tmp = p.with_suffix(f".{os.getpid()}.tmp")
    try:
        tmp.write_bytes(b)
        os.link(tmp, p)
    finally:
        tmp.unlink(missing_ok=True)


def summary():
    budget = get(Q / "budget.json")
    monitor = get(Q / "monitor/latest.json")
    d = get(Q / "decisions/最新.json")
    commits = {p.name.split(".")[0]: get(p) for p in (Q / "receipts").glob("*.ok.json")}
    table = {}
    stats = collections.defaultdict(list)
    hashlist = {}
    for k, rec in commits.items():
        if not k.startswith("100_"):
            continue
        run = Q / "runs" / rec["name"]
        s = rec["spec"]
        need(
            rec["ok"]
            and rec["rc"] == 0
            and rec["key"] == k
            and rec["sha"] == sha(Q / rec["script"])
            and get(run / "完成.json")["更新"] == s["end"],
            "回执不完整 " + k,
        )
        stats[str(s["end"])].append(rec["seconds"])
        table[k] = {}
        for n in (64, 130, 260, 520):
            if n > s["end"]:
                continue
            file = run / f"评估-{n:03d}.json"
            x = get(file)
            rows = x["逐局"]
            need(
                [r["初态"] for r in rows] == list(range(20, 50))
                and all(r["步"] <= 200 for r in rows)
                and x["整任务成功"] == sum(r["整任务成功"] for r in rows),
                "逐局不符",
            )
            table[k][str(n)] = x["整任务成功"]
            hashlist[str(file.relative_to(Q))] = sha(file)
    for name in (
        "云端交接.md",
        "任务书.md",
        "reports/锁定主结果.md",
        "reports/锁定主结果.json",
        "budget.json",
        "qmask.py",
        "qscore.py",
        "qtrain.py",
        "qscore_branch.py",
        "qscore_pairs.json",
        "qplan.py",
        "q72.py",
    ):
        hashlist[name] = sha(Q / name)
    primary = get(Q / "reports/锁定主结果.json")
    need(
        sha(Q / "reports/锁定主结果.md")
        == "33152d3ad80cc4cc25ad16db21da54acdbf96675fdacf6759823d3280d1f8a1e",
        "主结果变动",
    )
    need(
        budget["final"] == 1797758891
        and budget["end"] == 1797773291
        and budget["gpus"] == 3
        and budget["job"] == "__RSI_JOB_PRIMARY__",
        "预算错误",
    )
    return dict(
        获取时间=datetime.datetime.now(
            datetime.timezone(datetime.timedelta(hours=8))
        ).isoformat(),
        预算=budget,
        原始主结论=primary["结论"],
        调度=d["决策"],
        完成回执数=len(commits),
        巡检时间=monitor["at"],
        当前=monitor["current"],
        固定池逐局复算=table,
        实测慢速秒={k: max(v) for k, v in stats.items()},
        源证据=hashlist,
        晚期对照=d["证据"].get("晚期探索"),
        重载诊断=d["证据"].get("同进程重载诊断"),
    )


def branch_sample(rows):
    # 不看历史分支成败。各阶段各取六个不同轨迹，先全局覆盖再按预登记伪随机数破平局。
    rng = np.random.default_rng(20261218)
    count = collections.Counter()
    init = collections.Counter()
    chosen = []
    eligible = []
    for phase in range(4):
        opts = [
            r for r in rows if r["phase"] == phase and r["gate"] and r["exposure"] > 0
        ]
        eligible.append(len(opts))
        used = set()
        for i in range(6):
            avail = [r for r in opts if r["episode"] not in used] or opts
            row = min(
                avail,
                key=lambda r: (count[r["episode"]], init[r["init"]], rng.random()),
            )
            count[row["episode"]] += 1
            init[row["init"]] += 1
            used.add(row["episode"])
            chosen.append(row)
            opts.remove(row)
    need(len({r["row"] for r in chosen}) == 24, "抽样重复")
    return chosen, eligible


def build():
    paths = {
        k: Q / v
        for k, v in [
            ("plan", "plan.json"),
            ("score", "qscore.json"),
            ("contract", "qscore_contract.json"),
        ]
    }
    h = {k + "_sha": sha(p) for k, p in paths.items()}
    need(
        [x[:12] for x in h.values()]
        == ["75985fed62e6", "c6e0295bec3c", "81c3c1332a47"],
        "来源改变",
    )
    p, x, c = map(get, paths.values())
    split = p["split"]
    need(
        c["scorer_sha"] == sha(Q / "qscore.py")
        and c["heads"] == [9, 1]
        and c["primary"] == "main"
        and c["aggregation"] == "min"
        and c["action_shape"] == [5, 7]
        and c["sources"]["main"]["path"].endswith("30551")
        and c["plan"] == h["plan_sha"],
        "Q 评分协议",
    )
    need(
        len(split["train_demo"]) == 25 and len(split["train_online"]) == 13, "数据划分"
    )
    seeds = [742, 842, 942]
    used = {get(z).get("seed") for z in (Q / "queue").glob("*.json")}
    need(not used.intersection(seeds), "种子冲突，请先登记新种子")
    train = qmask.fixed_draws(p, 742, 130)
    pos = qmask.supervision_map(train, split)
    need((train < 5399).sum() == 6298 and (train >= 5399).sum() == 2152, "起点分配")
    counts = collections.Counter(train.ravel().tolist())
    for seed in seeds:
        a = qmask.fixed_draws(p, seed, 520)
        need(
            all(
                collections.Counter(chunk.ravel().tolist()) == counts
                for chunk in np.split(a, 4)
            ),
            "曝光不匹配",
        )
        qmask.supervision_map(a, split)
    _, orig = qscore.train_plan(split, qscore.logs(qscore.RUN))
    need(len(orig) == len(x) == 435, "完整块数")
    summaries = []
    sources = {}
    clip = 0
    ties = 0
    for expected, row in zip(orig, x, strict=True):
        need(all(row[k] == v for k, v in expected.items()), "块位置不符")
        j, t = row["episode"], row["start"]
        f = Q / "qscore_cache" / f"{j:03}-{t:03}.json"
        raw = get(f)
        need(
            raw["contract"] == h["contract_sha"]
            and raw["row"] == row
            and qscore.sha(np.array(raw["raw"], np.float32)) == row["action_sha"],
            "动作/缓存不符",
        )
        need(
            np.array(raw["normalized"]).shape == (9, 5, 7)
            and np.array(raw["sft_raw"]).shape == (4, 5, 7),
            "动作维度",
        )
        scores = raw["scores"]
        main = np.array(scores["main"]["q"])
        heads = np.array(scores["main"]["heads"])
        np.testing.assert_allclose(
            main, np.minimum(heads[9], heads[1]), atol=2e-5, rtol=2e-5
        )
        q = main[1:5]
        need(main[0] == row["q"] and q.tolist() == row["ref_q"], "候选错位")
        allq = np.average(
            np.sort(heads, axis=0)[:9, 1:5], axis=0, weights=np.arange(9, 0, -1)
        )
        tops = {k: int(np.argmax(scores[k]["q"][1:5])) for k in ("early", "seen")}
        tops["ensemble"] = int(np.argmax(allq))
        nr = int(np.sum(np.abs(np.asarray(raw["sft_raw"])) > 1))
        need(nr == row["clipped"], "裁剪不符")
        clip += nr
        ordered = sorted(q, reverse=True)
        sources[f.name] = sha(f)
        summaries.append(
            dict(
                row,
                exposure=counts[row["row"]],
                gate=bool(main[0] < q.mean()),
                top=int(np.argmax(q)),
                top_other=tops,
                q_sd=float(q.std()),
                near_tie=bool(ordered[0] - ordered[1] <= 1e-6),
                obs_sha=raw["obs_sha"],
                state_sha=raw["state_sha"],
                key=raw["key"],
            )
        )
    hits = [r for r in summaries if r["exposure"] and r["gate"]]
    tau = statistics.median(r["q_sd"] for r in hits)
    need(abs(tau - 0.00210744) < 1e-8, "温度不符 " + str(tau))
    for r in summaries:
        q = np.array(r["ref_q"])
        w = np.where(q >= q.mean(), np.exp((q - q.max()) / tau), 0)
        w /= w.sum()
        r.update(
            weights=w.tolist(),
            eligible=int(np.count_nonzero(w)),
            ess=float(1 / (w @ w)),
            max_weight=float(max(w)),
        )
    picked = [r for r in summaries if r["exposure"]]
    total = sum(r["exposure"] for r in hits)
    stages = [sum(r["exposure"] for r in hits if r["phase"] == i) for i in range(4)]
    options = [
        sum(r["exposure"] for r in hits if r["eligible"] == i) for i in range(1, 5)
    ]
    need(
        (
            len(picked),
            sum(r["exposure"] for r in picked),
            len(hits),
            total,
            stages,
            options,
        )
        == (277, 428, 137, 205, [51, 44, 48, 62], [33, 124, 48, 0]),
        "边界曝光核对失败",
    )
    expanded = {
        int(row)
        for row in train.ravel()
        if any(lo <= row <= hi - 5 for lo, hi in split["ranges"]["train_online"])
    }
    need(len(expanded) == 1295, "扩覆盖异常")
    chosen, available = branch_sample(summaries)
    byrow = {r["row"]: r for r in hits}
    gate = np.isin(train, list(byrow))
    need(
        int(gate.sum()) == 205
        and (pos[gate][:, :5] >= 0).all()
        and not np.any(gate[train < 5399]),
        "改动越界",
    )
    old = get(Q / "qscore_pairs.json")
    need(len(old) == 642 and sum(r["rep"] < 3 for r in old) == 552, "历史分支数")
    overlap = 0
    matched = 0
    for r in chosen:
        raw = get(Q / "qscore_cache" / f"{r['episode']:03}-{r['start']:03}.json")
        keys = {
            qscore.sha(a)
            for a in np.clip(np.asarray(raw["sft_raw"], np.float32), -1, 1)
        }
        records = [
            z for z in old if z["episode"] == r["episode"] and z["start"] == r["start"]
        ]
        overlap += bool(records)
        matched += sum(z["alternative_hash"] in keys for z in records)
    out = dict(
        完整块=len(summaries),
        实际边界=len(picked),
        边界曝光=sum(r["exposure"] for r in picked),
        门控起点=len(hits),
        门控曝光=total,
        阶段曝光=stages,
        合格候选数曝光=options,
        候选位置=total * 5,
        占在线监督=total * 5 / 21520,
        占全部监督=total * 5 / 84500,
        门控单批上限=int(gate.sum(axis=1).max()),
        温度=tau,
        非最高期望=sum((1 - r["max_weight"]) * r["exposure"] for r in hits),
        平均有效候选数=statistics.mean(r["ess"] for r in hits),
        平均最大权重=statistics.mean(r["max_weight"] for r in hits),
        夹紧标量占比=clip / (435 * 4 * 35),
        最高近并列=sum(r["near_tie"] for r in hits),
        最高一致率={
            k: sum(r["top"] == r["top_other"][k] for r in hits) / len(hits)
            for k in ("early", "seen", "ensemble")
        },
        扩覆盖总数=len(expanded),
        需补=len(expanded) - len(picked),
        分支可用=available,
        分支轨迹=len({r["episode"] for r in chosen}),
        分支布局=len({r["init"] for r in chosen}),
        旧分支同位置=overlap,
        旧分支候选指纹相符=matched,
    )
    return dict(
        **h,
        sources=c["sources"],
        cache_sha=sources,
        tau=tau,
        blocks=summaries,
        branch=chosen,
        summary=out,
        seeds=seeds,
        draw_sha={
            str(seed): qscore.sha(qmask.fixed_draws(p, seed, 130)) for seed in seeds
        },
        version="边界-v1",
        selection_seed=20261218,
        book_sha=sha(R / "任务书.md"),
        audit_sha=sha(Path(__file__)),
    )


if __name__ == "__main__":
    os.umask(0o077)
    if not (R / "Q72起点.json").exists():
        freeze(R / "Q72起点.json", summary())
    m = build()
    freeze(R / "manifest.json", m)
    freeze(R / "剂量.json", m["summary"])
    print(sha(R / "manifest.json"))
    print(json.dumps(m["summary"], ensure_ascii=False))
