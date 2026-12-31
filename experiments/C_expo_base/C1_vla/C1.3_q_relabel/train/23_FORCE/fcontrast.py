"""只读五步缓存，定量比较预登记处理的差异和 Q 排序敏感性。无模型推理。"""

import itertools
import os
import time
from pathlib import Path

import numpy as np

import floss
from faudit import Q, R, freeze, get, need, qmask, qscore, sha

MANIFEST = "0337d062d5a2460743460901cf6e62a41a818cc3953c47f2ffeb11e21fc9192b"


def compare():
    need(sha(R / "manifest.json") == MANIFEST, "清单变更")
    m = get(R / "manifest.json")
    need(sha(Q / "plan.json") == m["plan_sha"], "抽样计划变更")
    plan = get(Q / "plan.json")
    rows = [r for r in m["blocks"] if r["exposure"]]
    need(len(rows) == 277, "边界数不对")
    cache = {}
    scores = []
    pairs = list(itertools.combinations(range(10), 2))
    a, b = np.array(pairs).T
    for r in rows:
        f = Q / "qscore_cache" / f"{r['episode']:03}-{r['start']:03}.json"
        need(sha(f) == m["cache_sha"][f.name], "缓存变更")
        item = get(f)
        s = item["scores"]
        h = np.asarray(s["main"]["heads"])[:, :5]
        heads = np.minimum(h[a], h[b])
        main = np.array(s["main"]["q"])
        scores.append(
            np.vstack(
                [
                    main[:5],
                    np.r_[main[0], main[5:9]],
                    s["early"]["q"][:5],
                    s["seen"]["q"][:5],
                    heads.mean(0),
                    heads,
                ]
            )
        )
        if r["gate"]:
            cache[r["row"]] = (r, np.asarray(item["normalized"], dtype=np.float32)[:5])
    x = np.asarray(scores)
    need(np.isfinite(x).all() and x.shape == (277, 50, 5), "Q 维度或数值错误")
    g = x[:, :, 0] < x[:, :, 1:].mean(-1)
    t = x[:, :, 1:].argmax(-1)
    np.testing.assert_array_equal(g[:, 0], [r["gate"] for r in rows])
    np.testing.assert_array_equal(t[:, 0], [r["top"] for r in rows])
    np.testing.assert_array_equal(t[:, 4], [r["top_other"]["ensemble"] for r in rows])
    fixed = 5 + pairs.index((1, 9))
    need(
        (g[:, fixed] == g[:, 0]).all() and (t[:, fixed] == t[:, 0]).all(),
        "主头与原记录不一致",
    )
    gated = g[:, 0]
    matching = t == t[:, 0:1]
    diagnostics = {}
    for j, k in enumerate(
        ["main", "preclip", "early", "seen", "两两最小值均值"]
        + [f"头{i}-{l}" for i, l in pairs]
    ):
        both = gated & g[:, j]
        diagnostics[k] = {
            "门控翻转": int((g[:, j] != gated).sum()),
            "共同命中": int(both.sum()),
            "主命中内最高相同": int(matching[gated, j].sum()),
            "共同命中内最高相同": int(matching[both, j].sum()),
        }
    support = matching[gated, 5:].sum(1)
    stats = {
        "主门控数": len(cache),
        "实际抽到边界数": len(rows),
        "两两头组合数": 45,
        "主最高获得过半头组合支持": int((support >= 23).sum()),
        "主最高全票": int((support == 45).sum()),
        "主最高支持票中位数": float(np.median(support)),
        "主门控获得过半头组合支持": int((g[gated, 5:].sum(1) >= 23).sum()),
        "主最高平均支持率": float(support.mean() / 45),
        "明细": diagnostics,
    }
    choices = {}
    summaries = {}
    for seed in m["seeds"]:
        starts = qmask.fixed_draws(plan, seed, 130)
        need(qscore.sha(starts) == m["draw_sha"][str(seed)], "抽样指纹错误")
        obs = []
        arms = {"DU": [], "DT": [], "TU": [], "DB": [], "TB": [], "UB": []}
        for j, i in zip(*np.nonzero(np.isin(starts, list(cache))), strict=True):
            row = int(starts[j, i])
            r, act = cache[row]
            d, u, random, perm = floss.choose(
                np.asarray(r["weights"]), seed, int(j) + 1, int(i)
            )
            index = {"D": d + 1, "U": u + 1, "B": 0, "T": r["top"] + 1}
            obs.append(
                {
                    "step": int(j) + 1,
                    "slot": int(i),
                    "row": row,
                    "D": d,
                    "U": u,
                    "T": r["top"],
                    "quantile": random,
                    "permutation": perm,
                }
            )
            for pair, values in arms.items():
                p, q = [act[index[z]] for z in pair]
                diff = np.any(p != q, axis=1)
                values.append(
                    [
                        int(diff.any()),
                        int(diff.sum()),
                        float(np.sum((p.astype(float) - q) ** 2)),
                        int(np.count_nonzero(p[:, -1] != q[:, -1])),
                    ]
                )
        need(len(obs) == 205, "曝光不符")
        choices[str(seed)] = obs
        summary = {}
        for pair, values in arms.items():
            chunks, steps, ss, gdiff = np.array(values).sum(0)
            summary[pair] = {
                "不同动作块": int(chunks),
                "不同时间步": int(steps),
                "占全部监督": float(steps / 84500),
                "命中位置归一化动作均方根差": float(np.sqrt(ss / (205 * 35))),
                "末维数值不同步数": int(gdiff),
            }
        summary["选择摘要"] = floss.digest(
            np.asarray([[o[k] for k in ("T", "D", "U")] for o in obs], np.int32)
        )
        summaries[str(seed)] = summary
    return {
        "范围": "只用实抽训练起点的旧五步缓存与锁定抽样，未测真实训练或成功率。末维数值差不等于开合翻转。",
        "清单": MANIFEST,
        "代码散列": {
            p.name: sha(p) for p in [Path(__file__), R / "floss.py", Q / "qmask.py"]
        },
        "排序": stats,
        "计划差异": summaries,
        "抽样": choices,
    }


if __name__ == "__main__":
    os.umask(0o077)
    start = time.monotonic()
    data = compare()
    freeze(R / "decisions/五步敏感性.json", data)
    print({k: v for k, v in data["排序"].items() if k != "明细"})
    print(list(data["排序"]["明细"].items())[:5])
    for s, v in data["计划差异"].items():
        print(
            s,
            {
                p: (z["不同动作块"], z["不同时间步"])
                for p, z in v.items()
                if isinstance(z, dict)
            },
        )
    print("CPU墙钟秒", round(time.monotonic() - start, 3))
