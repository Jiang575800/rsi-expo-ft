"""任务 5 扩覆盖实验的 V 组。只转换抽样计划，不执行模型更新。"""

from collections import Counter
import hashlib
import json

import numpy as np

from relabel_check import choice, v_schedule


# 来自 12 月 29 日「分支与固定池配对复算.json」中的 V 接口测试。
_REFERENCE = {
    842: ("c789fc9ff4b0af5abe283f7c5bf9baf0e884e8af4d33383a5f2c2e566c3ee490", 384),
    942: ("2ac3bc22a89e2c2ff4272c35ae4baf4c21c1d3f33de086a8aa6e5f7fffe6f461", 367),
}


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def as_d(v_item, bank):
    """从一批 V 的记录恢复原 D 的十步候选，供同标签等价测试使用。"""
    w, slots, labels, active, rec = v_item
    restored = np.zeros_like(labels)
    choices = []
    for i, h in zip(np.flatnonzero(active), rec["选择"], strict=True):
        _check(h["slot"] == slots[i] and h["selected"] == h["V"], "V 候选与行号不符")
        restored[i] = bank[h["row"]]["normalized"][h["D"]]
        original = dict(h, selected=h["D"])
        del original["V"]
        choices.append(original)
    return w.copy(), slots.copy(), restored, active.copy(), dict(rec, 选择=choices)


def summary(v_plans, seed):
    """返回可写入预检记录的选择摘要。额外种子只记录实测值。"""
    seed = int(seed)
    rows = []
    changed = 0
    for step, (*_, rec) in enumerate(v_plans, 1):
        for h in rec["选择"]:
            rows.append([step, int(h["slot"]), int(h["row"]), int(h["V"])])
            changed += int(h["V"] != h["D"])
    stamp = hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()
    _check(len(v_plans) == 260 and len(rows) == 2072, "V 更新数或命中总数错误")
    distinct = len({row[2] for row in rows})
    _check(distinct == 673, "命中起点数与扩覆盖实验不符")
    if seed in _REFERENCE:
        _check((stamp, changed) == _REFERENCE[seed], "V 选择摘要或差异次数与原复算不符")
    return dict(训练种子=seed, 批数=len(v_plans), 命中起点数=distinct, 总门控曝光=len(rows),
                不同候选索引=changed, V标签计划摘要=stamp, 已核对历史摘要=seed in _REFERENCE,
                每批监督单位=650)


def convert(plans, bank, seed):
    """接收真实 floss50.schedule(..., 'D') 的计划及 bank49 候选库，返回 V 计划。"""
    seed = int(seed)
    _check(len(plans) == 260 and len(bank) == 1295, "需要扩覆盖版的完整 D 日程及候选库")
    expected = Counter({r: int(b["exposure"]) for r, b in bank.items() if b["gate"]})
    _check(len(expected) == 673 and sum(expected.values()) == 1036, "每轮门控记录不符")
    v_plans, stamp = v_schedule(plans, bank, expected=_REFERENCE.get(seed, (None,))[0])
    counts = [Counter(), Counter()]
    changed = 0
    for step, (d_item, v_item) in enumerate(zip(plans, v_plans, strict=True), 1):
        w, slots, labels, active, rec = v_item
        live = np.flatnonzero(active)
        _check(np.all(labels[active == 0] == 0), "候选填充不为零")
        _check(w.sum() == rec["原损失权重和"] and
               len(live) * 5 == rec["候选损失权重和"] and w.sum() + 5 * len(live) == 650,
               "每批损失权重有误")
        for i, h in zip(live, rec["选择"], strict=True):
            row = h["row"]
            counts[(step - 1) // 130][row] += 1
            # 重放原 D 的分位，防止把另一训练种子的计划误认作新种子。
            key = f"FORCE-v1/{seed}/{step}/{int(slots[i])}/draw".encode()
            rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:16], "little"))
            u = rng.random()
            entry = bank[row]
            _check(u == h["uniform"] and choice(entry["weights"], u) == h["D"], "原 D 抽样不符")
            q = np.asarray(entry["q"], dtype=float)[1:]
            good = np.flatnonzero(q >= q.mean())
            _check(h["V"] == good[min(int(u * len(good)), len(good) - 1)], "V 未按合格候选均匀抽样")
            np.testing.assert_array_equal(labels[i], entry["normalized"][h["V"]].astype(labels.dtype))
            changed += int(not np.array_equal(labels[i, :5], d_item[2][i, :5]))
        # 同标时送给训练入口的四个数组及抽样记录均须恢复为原 D。
        restored = as_d(v_item, bank)
        for actual, original in zip(restored[:4], d_item[:4], strict=True):
            _check(actual.dtype == original.dtype, "恢复 D 后数组类型变化")
            np.testing.assert_array_equal(actual, original)
        _check(restored[4] == d_item[4], "恢复 D 后曝光记录变化")
    _check(counts == [expected, expected], "每轮命中位置或次数变化")
    report = summary(v_plans, seed)
    _check(stamp == report["V标签计划摘要"], "V 计划摘要不一致")
    if seed in _REFERENCE:
        _check(changed == _REFERENCE[seed][1], "前五步变化窗口数与原复算不符")
    print("V 组标签核验", json.dumps(dict(report, 不同前五步窗口=changed), ensure_ascii=False), flush=True)
    return v_plans
