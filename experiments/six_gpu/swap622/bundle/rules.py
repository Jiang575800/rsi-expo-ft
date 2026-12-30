"""原生主奖励不变。教师提交区间内核验局部事件，优先回收失败局关屉动作。"""

import hashlib, json


def sha(b):
    return hashlib.sha256(b).hexdigest()


def tag(rows):
    return sha(
        json.dumps(
            [r["action"] for r in rows], separators=(",", ":"), allow_nan=False
        ).encode()
    )


def audit(d, review, source):
    n = d["n"]
    rows = d["rows"]
    assert (
        len(rows) == n
        and review["source"] == source
        and review["n"] == n
        and review["id"] == d["e"]
    )
    assert len(set(review["threads"])) == 2 and d["mode"] == "train"
    assert all(
        x["step"] == j
        and x["terminal"] == (j == n)
        and (x["closed"] and x["placed"])
        == bool(x["reward"])
        == (d["success"] and j == n)
        for j, x in enumerate(rows, 1)
    )
    assert d["success"] or n == 250
    assert not (d["origin"]["closed"] or d["origin"]["placed"])
    events = []
    wins = []
    accepted = set()
    for ev in review["events"]:
        a, b, k = ev["start"], ev["evidence"], ev["label"]
        entry = dict(**ev, valid=False)
        events.append(entry)
        if not (
            type(a) == type(b) == int
            and 0 <= a <= b - 10
            and b <= n
            and a in review["visible"]
            and b in review["visible"]
            and k in ("CLOSE", "PUT")
        ):
            entry["reason"] = "证据范围不合格"
            continue
        if k in accepted:
            entry["reason"] = "事件重复"
            continue
        if k == "CLOSE":
            end = next(
                (
                    j + 1
                    for j in range(a, b)
                    if rows[j]["closed"]
                    and (not j or not rows[j - 1]["closed"])
                    and j + 5 <= n
                    and all(x["closed"] for x in rows[j : j + 5])
                ),
                None,
            )
            if end is None or not rows[b - 1]["closed"]:
                entry["reason"] = "没有覆盖实际闭合动作或证据时未关严"
                continue
            # 必须包含至少一个真正推入到关闭的控制步。
            start = max(a, end - 10)
            if start + 10 > b or not rows[start + 9]["closed"]:
                entry["reason"] = "缺少完整闭合窗口"
                continue
            kind = "关屉"
        else:
            # 单项验收允许失败局确实把碗放到柜顶，另记当前抽屉是否关闭。
            end = next(
                (
                    j + 1
                    for j in range(a, b)
                    if rows[j]["placed"]
                    and (not j or not rows[j - 1]["placed"])
                    and all(x["placed"] for x in rows[j:b])
                ),
                None,
            )
            if end is None or (not d["success"] and b - end + 1 < 3):
                entry["reason"] = "未覆盖真实放置，或失败局上柜不足三步"
                continue
            start = max(a, end - 10)
            if start + 10 > b or not rows[start + 9]["placed"]:
                entry["reason"] = "缺少完整放置窗口"
                continue
            kind = "上柜"
        if any(abs(start - x["start"]) < 10 for x in wins):
            entry["reason"] = "动作重叠"
            continue
        entry.update(valid=True, reason="真实局部事件通过核验")
        accepted.add(k)
        block = rows[start : start + 10]
        assert start < end <= start + 10 and len(block) == 10
        wins.append(
            dict(
                id=f"{d['e']}-{k}",
                e=d["e"],
                init=d["i"],
                success=d["success"],
                label=k,
                event=kind,
                start=start,
                first=start + 1,
                last=start + 10,
                physical=end,
                closed_at_event=rows[end - 1]["closed"],
                evidence=[a, b],
                actions=tag(block),
                online=sorted({v["cmd"] for v in block}),
                threads=review["threads"],
                source=source,
            )
        )
    return dict(e=d["e"], i=d["i"], success=d["success"], events=events, windows=wins)


def choose(pool, used):
    # 优先配成一条来自失败和一条来自成功的窗口。各来源内轮换子任务和场景。
    ordered = sorted(
        pool.values(), key=lambda v: (used.count(v["id"]), v["e"], v["id"])
    )
    if not ordered:
        return []
    first = next(
        (w for w in ordered if not w["success"] and w["label"] == "CLOSE"), None
    )
    if first is None or (len(used) // 2) % 2:
        first = next((w for w in ordered if not w["success"]), ordered[0])
    other = [x for x in ordered if x["id"] != first["id"]]
    if not other:
        return [first["id"]] * 2
    other.sort(
        key=lambda x: (x["success"] == first["success"], x["label"] == first["label"])
    )
    return [first["id"], other[0]["id"]]
