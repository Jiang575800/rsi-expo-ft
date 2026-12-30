"""任务 1 零 API 归档复核。运行 python3 -B pair_audit.py，不重新推理或仿真。"""

import csv
import hashlib
import json
import math
import struct
from pathlib import Path
from random import Random
from statistics import quantiles

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3] / "raw/data"
BASE = ROOT / "RSI在线引导2026-12-19/零API"
HISTORY = ROOT / "RSI长程基座2026-12-12/任务1/混合SFT"
# 复核时固定的 21 份配对原件及 3 份历史对照，防止后续改动混入同一结果。
ARCHIVE = "6e1cc52b6cbf0765047e1f6572acfedf4c2b78eacd1af88257acfcb37bf2f661"
EVENTS = ("接触", "持续双指", "持续抬升", "同时抬升夹持")
LABELS = {
    (True, True): "双成",
    (False, False): "双败",
    (True, False): "仅A成功",
    (False, True): "仅B成功",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sources():
    paths = list(BASE.rglob("*.json")) + [
        HISTORY / name for name in ("逐局终测.json", "核验.json", "评估配置.json")
    ]
    hashes = {str(p.relative_to(ROOT)): digest(p.read_bytes()) for p in sorted(paths)}
    require(digest(json.dumps(hashes, sort_keys=True).encode()) == ARCHIVE, "归档与复核版本不符")
    return hashes


def milestones(trajectory, start_height):
    """事件取确认步，持续事件跨过观察窗边界时不得提前计入。"""
    counts = [0] * len(EVENTS)
    result = dict.fromkeys(EVENTS)
    for row in trajectory:
        delta = row["bowl_height"] - start_height
        lifted = delta >= 0.02 or math.isclose(delta, 0.02, abs_tol=1e-12, rel_tol=0)
        both = row["double_contact"]
        for j, flag in enumerate((row["contact"], both, lifted, lifted and both)):
            counts[j] = counts[j] + 1 if flag else 0
            if counts[j] == (1 if j == 0 else 3) and result[EVENTS[j]] is None:
                result[EVENTS[j]] = row["step"]
    return result


def check_branch(arm, branch, snap, receipt):
    cut, name = snap["step"], snap["candidate"] + arm
    trace, keys = branch["trajectory"], branch["keys"]
    require(branch["运行核验"] == receipt, name + " 运行配置不符")
    require(
        snap["observations"][-1] == dict(branch["initial_physics"], step=cut), name + " 切点物理量不符"
    )
    require(0 < len(trace) == branch["step"] - cut <= 250 - cut, name + " 轨迹长度异常")
    require(
        len(keys) == (len(trace) + 4) // 5
        and keys[0] == snap["key"]
        and len(set(map(tuple, keys))) == len(keys),
        name + " 采样键长度、起始或重复异常",
    )
    for j, row in enumerate(trace, 1):
        require(row["step"] == cut + j, name + " 步号不连续")
        expected = receipt["subgoal" if arm == "B" and j <= 50 else "main"]
        require(row["prompt"] == expected, name + " 指令不符")
        require(len(row["action"]) == 7 and all(-1 <= v <= 1 for v in row["action"]), name + " 动作越界")
        require(
            row["closed"] and (not row["double_contact"] or row["contact"]), name + " 关屉或接触记录异常"
        )
        require(
            (row["placed"] and row["closed"]) == (j == len(trace) and branch["success"]),
            name + " 原生成功判据异常",
        )
    require(branch["success"] or branch["step"] == 250, name + " 超时步不符")
    times = milestones(trace, branch["initial_physics"]["bowl_height"])
    for event, column in zip(EVENTS, ("首次接触目标碗", "双指接触持续3步", "抬升至少2厘米且持续3步")):
        t = times[event]
        require(
            branch["指标"]["短窗"][column]["确认步"] == (t if t and t <= cut + 50 else None),
            name + " 短窗事件不符",
        )
    last = trace[-1]
    return {
        **times,
        "末步": branch["step"],
        "成功": branch["success"],
        "末步接触": last["contact"],
        "末步双指": last["double_contact"],
        "首次碗柜接触": next((r["step"] for r in trace if r["bowl_cabinet_contact"]), None),
    }


def pair_row(record, lock, receipt, old):
    s = record["snapshot"]
    name, cut, i = s["candidate"], s["step"], s["init_id"]
    raw = (json.dumps(s, ensure_ascii=False, allow_nan=False) + "\n").encode()
    require(digest(raw) == lock["snapshot_sha256"][name]["json"], name + " 快照摘要不符")
    require(
        s["env_seed"] == s["policy_seed"] == 42
        and name == f"{i:02d}-42-{cut:03d}"
        and 70 <= cut <= 190
        and cut % 5 == 0,
        name + " 初态、种子或切点不符",
    )
    actions = b"".join(struct.pack("<7f", *a) for a in s["actions"])
    require(len(s["actions"]) == cut and digest(actions) == s["prefix_sha256"], name + " 动作摘要不符")
    a, b = record["A"], record["B"]
    common = min(len(a["keys"]), len(b["keys"]))
    require(
        a["keys"][:common] == b["keys"][:common] and a["tokens"] != b["tokens"],
        name + " 配对随机键或文本编码不符",
    )
    require(
        record["teacher_calls"] == record["updates"] == 0 and record["weights"] == receipt["weights"],
        name + " 调用、更新或权重不符",
    )
    outcome = LABELS[a["success"], b["success"]]
    require(record["结果"] == outcome and old["init_id"] == i, name + " 结果或历史编号不符")
    reason = lock["review"]["judgments"][name]["原因"]
    row = {
        "初态": i,
        "切点": cut,
        "明确停滞": "停滞了" in reason,
        "结局": outcome,
        "重叠键数": common,
        "历史成功": old["success"],
        "历史末步": old["steps"],
    }
    for arm in "AB":
        result = check_branch(arm, record[arm], s, receipt)
        row.update({arm + k: v for k, v in result.items()})
    return row


def four(rows, predicate):
    groups = {label: [] for label in LABELS.values()}
    for row in rows:
        label = LABELS[predicate(row, "A"), predicate(row, "B")]
        groups[label].append(row["初态"])
    n = {key: len(ids) for key, ids in groups.items()}
    return {
        "A": n["双成"] + n["仅A成功"],
        "B": n["双成"] + n["仅B成功"],
        "仅A": groups["仅A成功"],
        "仅B": groups["仅B成功"],
        "双成": n["双成"],
        "双败": n["双败"],
    }


def occurred(row, key, window):
    return row[key] is not None and row[key] <= min(250, row["切点"] + window)


def windows(rows):
    return {
        label: {e: four(rows, lambda r, c, e=e, w=w: occurred(r, c + e, w)) for e in EVENTS}
        for label, w in (("50步", 50), ("75步", 75), ("终局", 250))
    }


def final(rows):
    return {
        "初态": [r["初态"] for r in rows],
        "对数": len(rows),
        **four(rows, lambda r, c: r[c + "成功"]),
    }


def interval(rows):
    rng = Random(42)
    # 沿用原汇总代码的排序，再固定随机种子抽样，避免结果受逐对文件顺序影响。
    delta = sorted(r["B成功"] - r["A成功"] for r in rows)
    n = len(delta)
    samples = [sum(rng.choices(delta, k=n)) for _ in range(10_000)]
    q = quantiles(samples, n=40, method="inclusive")
    return [q[0] / n, q[-1] / n]


def terminal_contact(rows, arm):
    wins = [r for r in rows if r[arm + "成功"]]
    return {
        "成功数": len(wins),
        "仍有手指接触": sum(r[arm + "末步接触"] for r in wins),
        "仍有双指接触": sum(r[arm + "末步双指"] for r in wins),
        "首次碗柜接触恰在终局": sum(r[arm + "首次碗柜接触"] == r[arm + "末步"] for r in wins),
    }


def audit():
    hashes = sources()
    lock, receipt = load(BASE / "锁定快照.json"), load(BASE / "运行核验.json")
    scan = load(BASE / "主令筛查.json")
    candidates = [k for r in scan for k in r["candidates"]]
    require(
        lock["review"] == load(BASE / "人工核验.json")
        and candidates == load(BASE / "待人工核验.json")["candidates"],
        "人工核验或候选名单不符",
    )
    selected = {}
    for name in candidates:
        i = int(name.split("-")[0])
        if i not in selected and lock["review"]["judgments"][name]["通过"]:
            selected[i] = name
    require(list(selected.values()) == lock["selected"] and len(selected) == 14, "封存名单不符")
    old = load(HISTORY / "逐局终测.json")["tasks"]["libero90_task_1"]["trials"]
    history = {r["init_id"]: r for r in old}
    require(
        receipt["weights"] == load(HISTORY / "核验.json")["重建检查点SHA256"]
        and receipt["teacher_calls"] == receipt["updates"] == 0
        and receipt["lora"]
        and "--seed=42" in load(HISTORY / "评估配置.json")["命令"],
        "历史配置不可比",
    )
    rows = [
        pair_row(load(BASE / f"分支结果/{name}.json"), lock, receipt, history[i])
        for i, name in selected.items()
    ]
    outcome = final(rows)
    paired = interval(rows)
    original = load(BASE / "配对汇总.json")["summary"]
    require(
        {k: sum(r["结局"] == k for r in rows) for k in LABELS.values()} == original["四格计数"]
        and paired == original["配对95%区间"]["区间"],
        "四格汇总或配对区间不符",
    )
    explicit = [r for r in rows if r["明确停滞"]]

    def cutoff(r):
        return occurred(r, "B持续抬升", 50)

    report = {
        "方法": "已有轨迹复核，未重跑。CSV 步号从开局计，空值表示未发生。持续事件以连续 3 步的第 3 步计，抬升相对切点至少 2 厘米。同时抬升夹持要求同三步均满足高度和双指接触。",
        "核验": {
            "初态数": len(scan),
            "含候选初态数": sum(bool(s["candidates"]) for s in scan),
            "候选数": len(candidates),
            "锁定对数": len(rows),
            "重叠随机键": sum(r["重叠键数"] for r in rows),
            "分支控制步": sum(r[c + "末步"] - r["切点"] for r in rows for c in "AB"),
            "两种抬升确认步逐局一致": all(
                r[c + "持续抬升"] == r[c + "同时抬升夹持"] for r in rows for c in "AB"
            ),
        },
        "分支后累计事件": windows(rows),
        "原生终局": {
            **outcome,
            "净变化": (outcome["B"] - outcome["A"]) / len(rows),
            "配对95%区间": paired,
            "方法": "按初态配对重采样 10000 次，种子 42。差值和区间以比例计。",
            "原定门槛": original["推进数值门槛"],
        },
        "开局后累计成功（事后描述）": {
            str(w): four(rows, lambda r, c, w=w: r[c + "成功"] and r[c + "末步"] <= w)
            for w in (200, 220, 250)
        },
        "首次接触顺序": {
            "B先接触且A也接触": [
                r["初态"] for r in rows if r["A接触"] and r["B接触"] and r["B接触"] < r["A接触"]
            ],
            "同时接触": [r["初态"] for r in rows if r["A接触"] and r["A接触"] == r["B接触"]],
            "只有B接触": [r["初态"] for r in rows if r["B接触"] and not r["A接触"]],
        },
        "仅明确批注停滞了（敏感性）": {**final(explicit), "累计事件": windows(explicit)},
        "按B第50步已确认抬升分层（事后描述，不能推断因果）": {
            "已抬": final([r for r in rows if cutoff(r)]),
            "未抬": final([r for r in rows if not cutoff(r)]),
        },
        "成功点接触": {c: terminal_contact(rows, c) for c in "AB"},
        "限制": "原生 Close 与 On 同时成立即停止，无法判断脱手后的稳定性。不同运行的同编号主令轨迹有差异，旧 A 不能替代本轮 A。未模拟改变切回时机后的新动作。",
        "12月12日历史A对照": {
            "成败一致": sum(r["历史成功"] == r["A成功"] for r in rows),
            "末步一致": sum(r["历史末步"] == r["A末步"] for r in rows),
            "成败翻转": [r["初态"] for r in rows if r["历史成功"] != r["A成功"]],
        },
        "数据源（相对 raw/data 的 SHA-256）": hashes,
    }
    return report, rows


if __name__ == "__main__":
    report, rows = audit()
    (HERE / "分支复核.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with (HERE / "分支逐对.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(report["核验"], report["原生终局"])
