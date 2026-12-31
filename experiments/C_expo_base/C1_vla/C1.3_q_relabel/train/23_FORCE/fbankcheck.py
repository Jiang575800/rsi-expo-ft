"""对 36b 成品做只读重算，不改主清单、训练接口或启动资格。"""

import argparse
import os
from pathlib import Path

import numpy as np

import fcandidate as c
from faudit import Q, R, freeze, get, need, sha


def review(stage):
    root = R / "bank36b"
    src = root / (stage + ".npz")
    z = get(root / (stage + ".json"))
    design = get(root / "design.json")
    receipt = get(Q / "receipts" / f"202_bank36b_{stage}.ok.json")
    m, digest, _ = c.setup(R)
    need(
        receipt["ok"]
        and receipt["rc"] == 0
        and receipt["key"] == f"202_bank36b_{stage}"
        and receipt["sha"] == z["code"] == design["code"] == sha(Q / "qbank36b.py"),
        "代码或调度凭据不符",
    )
    need(
        z["passed"] is True
        and z["stage"] == stage
        and z["source"] == digest == design["source"]["manifest.json"]
        and z["sha"] == sha(src),
        "缓存与回执不符",
    )
    rows = c.pilot(m) if stage == "screen" else m["blocks"]
    with np.load(src, allow_pickle=False) as f:
        a = {k: f[k] for k in f.files}
    need(len(rows) == len(z["details"]) == len(a["rows"]) == z["n"], "数量不符")
    changes = []
    ab = []
    chosen = {x["row"] for x in m["branch"]}
    for i, (r, v) in enumerate(zip(rows, z["details"], strict=True)):
        f = Q / "qscore_cache" / f"{r['episode']:03}-{r['start']:03}.json"
        need(v["cache"] == m["cache_sha"][f.name] == sha(f), "旧档变化")
        rec = get(f)
        q = a["q"][i].astype(float)
        check = v["repeat"]
        need(
            r["row"] == v["row"] == int(a["rows"][i])
            and check["key"] == rec["key"]
            and all(check[k] == rec[k] for k in ("obs_sha", "state_sha")),
            "起点或键错位",
        )
        need(
            all(
                x is True
                for k, x in check.items()
                if k.endswith("_exact") or k == "q_close"
            ),
            "重复生成未通过",
        )
        np.testing.assert_array_equal(a["observed"][i], rec["normalized"][0])
        np.testing.assert_array_equal(a["recorded_raw"][i], rec["raw"])
        g, t, w = c.policy(q, m["tau"])
        need(
            (g != r["gate"]) == v["gate_changed"]
            and (t != r["top"]) == v["top_changed"],
            "门控或排序统计不符",
        )
        ab.append(dict(r, q=float(q[0]), ref_q=q[1:].tolist()))
        prefix = a["actions"][i, :, :5]
        before = np.asarray(rec["normalized"])[1:5]
        diff = np.abs(before - prefix)
        changes.append(
            {
                "行": r["row"],
                "门控改变": g != r["gate"],
                "最高改变": t != r["top"],
                "支持集改变": not np.array_equal(w > 0, np.asarray(r["weights"]) > 0),
                "四候选排序改变": not np.array_equal(
                    np.argsort(q[1:], kind="stable"),
                    np.argsort(r["ref_q"], kind="stable"),
                ),
                "动作最大差": float(diff.max()),
                "前五步Q最大差": float(np.abs(np.r_[r["q"], r["ref_q"]] - q).max()),
                "最大软权重差": float(np.abs(w - r["weights"]).max()),
                "末维符号变化步数": int(
                    np.count_nonzero(
                        (np.clip(np.asarray(rec["sft_raw"]), -1, 1)[:, :, -1] >= 0)
                        != (a["clipped"][i, :, :5, -1] >= 0)
                    )
                ),
                "旧门控曝光": r["exposure"] * r["gate"],
                "新门控曝光": r["exposure"] * g,
                "原分支": r["row"] in chosen,
            }
        )
    c.validate_arrays(a, ab)
    info = {
        k: sum(x[k] for x in changes)
        for k in [
            "门控改变",
            "最高改变",
            "支持集改变",
            "四候选排序改变",
            "末维符号变化步数",
            "旧门控曝光",
            "新门控曝光",
            "原分支",
        ]
    }
    info.update(
        {
            k: max(x[k] for x in changes)
            for k in ["动作最大差", "前五步Q最大差", "最大软权重差"]
        }
    )
    out = {
        "范围": "只对保存的十步候选做源文件、逐起点指纹、前五步 Q 及差异统计。旧温度冻结。未认证训练或闭环。",
        "阶段": stage,
        "数量": len(rows),
        "脚本": sha(Path(__file__)),
        "候选": z["sha"],
        "清单": digest,
        "统计": info,
        "逐起点": changes,
    }
    freeze(R / "decisions" / f"复核36b-{stage}.json", out)
    print(stage, len(rows), info)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["screen", "all"])
    review(parser.parse_args().stage)
