"""独立验收。只在模型给出的区间内取动作，举证不符时拒绝，不用真值生成替代标注。"""

import hashlib, json


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def stable(rows):
    return next((t for t in range(5, len(rows) + 1, 5) if all(v["closed"] for v in rows[t - 5 : t])), None)


def tag(rows):
    return hashlib.sha256(
        json.dumps([v["action"] for v in rows], separators=(",", ":")).encode()
    ).hexdigest()


def validate(d, review, src):
    rows = d["rows"]
    n = len(rows)
    check(
        (d["init"], d["step"], src) == (review["id"], review["n"], review["source"])
        and d["init"] in range(14)
        and n == d["step"]
        and d["arm"] == "C"
        and len(review["threads"]) == 2,
        "标注与引导轨迹不匹配",
    )
    check(
        all(
            r["step"] == t
            and len(r["action"]) == 7
            and (r["closed"] and r["placed"]) == (t == n and d["success"])
            for t, r in enumerate(rows, 1)
        ),
        "物理终止异常",
    )
    t = stable(rows)
    ordered = bool(
        t
        and all(r["closed"] for r in rows[t - 1 :])
        and not any(r["placed"] or r["contact"] for r in rows[:t])
    )
    eligible = d["success"] and bool(d["cut"]) and ordered
    output = []
    samples = []
    used = set()
    for event in review["events"]:
        a, b, label = event["start"], event["evidence"], event["label"]
        result = dict(**event, valid=False, train=False)
        output.append(result)
        if not (
            type(a) == type(b) == int
            and 0 <= a <= b - 10
            and b <= n
            and a in review["visible"]
            and b in review["visible"]
        ):
            result["reason"] = "时间范围或证据帧不合法"
            continue
        if label in used:
            result["reason"] = "同一阶段重复"
            continue
        if label == "CLOSE":
            # 终点必须位于已关区间，且观察窗内确实存在关屉动作。
            first = next(
                (
                    j
                    for j in range(a, b)
                    if rows[j]["closed"]
                    and (j == 0 or not rows[j - 1]["closed"])
                    and j + 5 <= n
                    and all(v["closed"] for v in rows[j : j + 5])
                ),
                None,
            )
            if first is None or not rows[b - 1]["closed"]:
                result["reason"] = "未覆盖实际关屉或证据时未关严"
                continue
            start = max(a, first + 1 - 10)
            windows = [(start, "推入")]
        elif label == "PUT":
            if not rows[b - 1]["placed"] or not rows[b - 1]["closed"] or t is None or t > b - 10:
                result["reason"] = "未在证据步同时满足碗上柜和抽屉关闭"
                continue
            windows = [(b - 10, "上柜")]
            contact = next(
                (j for j in range(max(a, t), b - 2) if all(r["double_contact"] for r in rows[j : j + 3])),
                None,
            )
            if contact is not None:
                lift = next(
                    (
                        j
                        for j in range(contact, b)
                        if "bowl_height" in rows[j]
                        and rows[j]["bowl_height"] - rows[0]["bowl_height"] >= 0.05
                    ),
                    None,
                )
                if lift is not None:
                    windows.append((lift - 4, "抬升"))
                windows.append((contact - 4, "双指接触"))
        else:
            raise ValueError("未知子命令")
        result.update(
            valid=True, train=eligible, reason="通过" if eligible else "仅归档，未切令、整局失败或顺序不符"
        )
        used.add(label)
        if not eligible:
            continue
        for start, kind in windows:
            if start < a or start + 10 > b or (label == "PUT" and start < t):
                continue
            if any(abs(x["start"] - start) < 10 for x in samples):
                continue
            block = rows[start : start + 10]
            samples.append(
                dict(
                    init=d["init"],
                    seed=d["seed"],
                    source=src,
                    threads=review["threads"],
                    start=start,
                    first=start + 1,
                    last=start + 10,
                    label=label,
                    event=kind,
                    range=[a, b],
                    actions_sha=tag(block),
                    online=list(dict.fromkeys(x["prompt"] for x in block)),
                )
            )
    return dict(
        init=d["init"],
        seed=d["seed"],
        cut=d["cut"],
        stable=t,
        step=n,
        success=d["success"],
        eligible=eligible,
        events=output,
        windows=samples,
    )


def schedule(windows):
    # 单步各取一个子任务，先覆盖不同场景及动作类型，小池按序循环。
    close = [i for i, v in enumerate(windows) if v["label"] == "CLOSE"]
    put = [i for kind in ("上柜", "双指接触", "抬升") for i, v in enumerate(windows) if v["event"] == kind]
    check(close and put, "未形成两个阶段有效动作，不能训练")
    check(any(windows[x]["init"] == windows[y]["init"] for x in close for y in put), "没有同局双阶段证据")
    return [[close[j % len(close)], put[j % len(put)]] for j in range(5)]
