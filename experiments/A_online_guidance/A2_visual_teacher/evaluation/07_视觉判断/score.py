"""任务 1 逐次重规划首批 30 局。只对完整配对出报告，不执行推理。"""
import argparse
import csv
import hashlib
import io
import json
import random
from collections import Counter
from pathlib import Path

CONTROLS = (Path(__file__).resolve().parent.parent /
            "在线引导单卡-20261221/回执/20261224-170438/逐现场配对结果.csv")
SEED = 4200042
LAYOUTS = range(20, 50)
N_BOOT = 10_000
TIMING = ("同步", "早切", "晚切", "漏切", "S未触发却切令", "双方未切")
PHYSICAL = ("已关稳", "切时仍开", "已关但未满5步", "未切")
FIELDS = {"init", "seed", "cut", "success", "step", "source", "calls",
          "errors", "closed_at_cut", "stable_at_cut"}


def require(cond, message):
    if not cond:
        raise ValueError(message)


def load_controls(path=CONTROLS):
    out = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["任务"] != "1" or row["动作种子"] != str(SEED):
                continue
            i = int(row["布局"])
            require(i in LAYOUTS and i not in out, f"对照布局异常或重复 {i}")
            out[i] = {
                "A": int(row["全程主令A成功"]), "S": int(row["短令S成功"]),
                "M": int(row["互换M成功"]), "a_end": int(row["A结束步"]),
                "s_end": int(row["S结束步"]), "m_end": int(row["M结束步"]),
                "s_cut": int(row["本局介入步"] or 0) or None,
                "m_cut": int(row["互换实际步"] or 0) or None,
            }
    require(set(out) == set(LAYOUTS), "对照未覆盖指定的30个布局")
    require([sum(v[k] for v in out.values()) for k in "AS"] == [14, 18]
            and sum(v["s_cut"] is not None for v in out.values()) == 22,
            "历史首批 A、S 对照校验失败")
    return out


def check_episode(r, b):
    i, t, step, s = r["init"], r["cut"], r["step"], b["s_cut"]

    def check(ok, why):
        require(ok, f"布局 {i}，{why}")

    check(type(r["seed"]) is int and r["seed"] == SEED, "动作种子错误")
    check(type(r["success"]) is bool and type(step) is int and 1 <= step <= 250
          and (r["success"] or step == 250), "终局标志或步数错误")
    check(isinstance(r["source"], str) and r["source"].strip(), "缺少轨迹来源")
    closed, stable = r["closed_at_cut"], r["stable_at_cut"]
    terminal = (int(r["success"]), step)
    if t is None:
        check(closed is None and stable is None, "未切令不应填入切时状态")
        check(terminal == (b["A"], b["a_end"]), "未切令的终局与 A 不符")
    else:
        check(type(t) is int and 5 <= t < min(b["a_end"], step) and t % 5 == 0,
              "切点越界或不在重规划点")
        check(type(closed) is bool and type(stable) is bool, "缺少切点物理状态")
        check(not stable or (closed and s is not None and t >= s), "关稳状态与真值首切点矛盾")
        check(t != s or stable, "与 S 同步时未关稳")
        for arm in ("S", "M"):
            if t == b[arm.lower() + "_cut"]:
                check(terminal == (b[arm], b[arm.lower() + "_end"]),
                      f"同切点终局与 {arm} 不符")
    n = (t if t is not None else step - 1) // 5
    check(type(r["calls"]) is int and r["calls"] == n, f"应有 {n} 次逻辑询问")
    check(type(r["errors"]) is int and 0 <= r["errors"] <= n - (t is not None),
          "失败询问数错误")


def timing(t, s):
    if t is None:
        return "双方未切" if s is None else "漏切"
    if s is None:
        return "S未触发却切令"
    return "同步" if t == s else ("早切" if t < s else "晚切")


def physical(r):
    if r["cut"] is None:
        return "未切"
    if r["stable_at_cut"]:
        return "已关稳"
    return "已关但未满5步" if r["closed_at_cut"] else "切时仍开"


def pair(rows, new, old):
    diffs = [r[new] - r[old] for r in rows]
    return {"救回": diffs.count(1), "损失": diffs.count(-1), "净增": sum(diffs)}


def paired_ci(rows, new, old):
    # 每布局只有一个动作种子。按布局整对抽样，以经验分位数报告区间。
    rng = random.Random(SEED)
    diffs = [r[new] - r[old] for r in rows]
    n = len(diffs)
    samples = sorted(sum(rng.choices(diffs, k=n)) for _ in range(N_BOOT))
    return [round(100 * samples[j] / n, 2) for j in (N_BOOT // 40 - 1, 39 * N_BOOT // 40 - 1)]


def breakdown(rows, column, levels):
    out = {}
    for name in levels:
        sub = [r for r in rows if r[column] == name]
        out[name] = {"局数": len(sub), **{k: sum(r[k] for r in sub) for k in "ASG"},
                     "G−A": pair(sub, "G", "A"), "G−S": pair(sub, "G", "S"),
                     "布局": [r["布局"] for r in sub]}
    return out


def score(episodes, controls):
    require(isinstance(episodes, list) and len(episodes) == len(LAYOUTS), "须提供完整30局")
    by_id = {}
    for r in episodes:
        require(isinstance(r, dict) and FIELDS <= r.keys(), "逐局记录缺字段")
        i = r["init"]
        require(type(i) is int and i in LAYOUTS and i not in by_id, f"布局异常或重复 {i}")
        check_episode(r, controls[i])
        by_id[i] = r
    rows = []
    for i in LAYOUTS:
        r, b = by_id[i], controls[i]
        t, s, g = r["cut"], b["s_cut"], int(r["success"])
        rows.append({
            "布局": i, "动作种子": SEED, "A": b["A"], "S": b["S"], "G": g,
            "G−A": g - b["A"], "G−S": g - b["S"], "S切点": s, "G切点": t,
            "G比S晚几步": t - s if t and s else None,
            "切令时机": timing(t, s), "切时状态": physical(r),
            "切时已关": r["closed_at_cut"], "切时连续5步已关": r["stable_at_cut"],
            "A结束步": b["a_end"], "S结束步": b["s_end"], "G结束步": r["step"],
            "G轨迹来源": r["source"], "逻辑询问": r["calls"], "失败询问": r["errors"],
        })
    n = len(rows)
    comparisons = {}
    for new, old in ("GA", "GS", "SA"):
        res = pair(rows, new, old)
        comparisons[f"{new}−{old}"] = {
            **res, "净差百分点": round(100 * res["净增"] / n, 2),
            "95%区间百分点": paired_ci(rows, new, old),
        }
    early = [r for r in rows if r["切令时机"] == "早切"]
    false = [r for r in rows if r["切时连续5步已关"] is False]
    stats = {
        "动作种子": SEED, "布局数": n, "成功局数": {k: sum(r[k] for r in rows) for k in "ASG"},
        "重采样": {"单位": "布局", "次数": N_BOOT, "随机种子": SEED, "方法": "经验分位数"},
        "配对": comparisons, "切令时机": breakdown(rows, "切令时机", TIMING),
        "切时状态": breakdown(rows, "切时状态", PHYSICAL),
        "早切细分": breakdown(early, "切时状态", PHYSICAL[1:3]),
        "未关稳就切令": {"局数": len(false), **pair(false, "G", "A")},
        "G切令局数": sum(r["G切点"] is not None for r in rows),
        "保住S救回": [r["布局"] for r in rows if not r["A"] and r["S"] and r["G"]],
        "避免S损失": [r["布局"] for r in rows if r["A"] and not r["S"] and r["G"]],
        "新增损失": [r["布局"] for r in rows if r["A"] and r["S"] and not r["G"]],
        "新增救回": [r["布局"] for r in rows if not r["A"] and not r["S"] and r["G"]],
        "逻辑询问": sum(r["逻辑询问"] for r in rows),
        "失败询问": sum(r["失败询问"] for r in rows),
        "有失败询问的布局": [r["布局"] for r in rows if r["失败询问"]],
        "G轨迹来源": dict(Counter(r["G轨迹来源"] for r in rows)),
    }
    return stats, rows


def markdown(d):
    n, wins, pairs = d["布局数"], d["成功局数"], d["配对"]
    base, ref = pairs["G−A"], pairs["S−A"]
    lines = [
        "# 任务 1｜逐次判断关屉，首批 30 局", "",
        f"G 成功 **{wins['G']}/{n}** 局，相对全程主令 A 救回 {base['救回']} 局，"
        f"损失 {base['损失']} 局，净增 {base['净增']:+d} 局（{base['净差百分点']:+.2f} 个百分点）。", "",
        "同一动作种子 4200042，布局 20–49 各一局。A 全程使用主命令，S 由仿真器判断连续 5 步关稳，"
        "G 由 GPT-6.2 Sol low 在重规划点看最近 5 步双视角画面。首次确认后给放碗子令最多 50 步。"
        "成功要求同一步抽屉关闭且黑碗在柜顶。未切令、误切及请求失败局均计入。", "",
        "## 整局效果", "",
        "| 组别 | 成功局数 | 成功率 |", "| --- | ---: | ---: |",
        *[f"| {k} | {v}/{n} | {v/n:.2%} |" for k, v in wins.items()], "",
        "| 配对 | 救回 | 损失 | 净增 | 差值（百分点） | 95% 区间（百分点） |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, v in pairs.items():
        lo, hi = v["95%区间百分点"]
        lines.append(f"| {label} | {v['救回']} | {v['损失']} | {v['净增']:+d} | "
                     f"{v['净差百分点']:+.2f} | {lo:+.2f} 至 {hi:+.2f} |")
    lines += [
        "", "前组成功、后组失败计作救回，反向计作损失。按布局有放回整对重采样 10,000 次，"
        "取第 2.5% 和 97.5% 经验分位数。区间只反映这批布局的波动，未覆盖其他动作种子。", "",
        f"历史 690 局的 S−A 为 +8.26 个百分点。这 30 局的 S−A 为 {ref['净差百分点']:+.2f} 个百分点，"
        "一局就影响 3.33 个百分点。首批用于检查可行性与误切，尚不能据此确认稳定复现或两组等效。", "",
        "## 切令和损益", "",
        f"S 原先救回的 {ref['救回']} 局里，G 保住 {len(d['保住S救回'])} 局。"
        f"S 原先损失的 {ref['损失']} 局里，G 避免 {len(d['避免S损失'])} 局。"
        f"A 和 S 都成功、G 失败的有 {len(d['新增损失'])} 局，"
        f"A 和 S 都失败、G 成功的有 {len(d['新增救回'])} 局。", "",
    ]
    for key in ("切令时机", "切时状态", "早切细分"):
        lines += [f"| {key} | 局数 | A 成功 | S 成功 | G 成功 | 相对 A 救回 | 损失 | 净增 |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for label, v in d[key].items():
            p = v["G−A"]
            lines.append(f"| {label} | {v['局数']} | {v['A']} | {v['S']} | {v['G']} | "
                         f"{p['救回']} | {p['损失']} | {p['净增']:+d} |")
        lines.append("")
    f = d["未关稳就切令"]
    lines += [
        f"G 共切令 {d['G切令局数']} 局，其中 {f['局数']} 局在切换时未满足连续 5 步关稳，"
        f"相对 A 救回 {f['救回']} 局、损失 {f['损失']} 局。"
        "漏切指 S 有切点但 G 全程未切。G 早切后，S 切点只代表原主令轨迹上的反事实时刻。"
        "三张表分别按时间和物理状态分组，再单看早切子集，不能跨表相加。", "",
        "## 调用与轨迹来源", "",
        f"共 {d['逻辑询问']} 次逻辑询问，失败 {d['失败询问']} 次，涉及 {len(d['有失败询问的布局'])} 局。"
        "失败时维持主令。次数不含重试，不能据此直接估算账单。", "",
        "| G 轨迹来源 | 局数 |", "| --- | ---: |",
        *[f"| {k} | {v} |" for k, v in d["G轨迹来源"].items()], "",
        "本轮测量在当前重规划点立即应用判断的效果。实际异步延迟对成功率的影响仍待验证。", "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--controls", type=Path, default=CONTROLS)
    args = parser.parse_args()
    data = args.summary.read_bytes()
    stats, rows = score(json.loads(data), load_controls(args.controls))
    stats["输入SHA256"] = {"本轮": hashlib.sha256(data).hexdigest(),
                         "对照": hashlib.sha256(args.controls.read_bytes()).hexdigest()}
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    files = {"逐局.csv": buf.getvalue().encode("utf-8-sig"),
             "统计.json": (json.dumps(stats, ensure_ascii=False, indent=2) + "\n").encode(),
             "结果.md": markdown(stats).encode()}
    args.out.mkdir(exist_ok=True, parents=True)
    for name, content in files.items():
        dest = args.out / name
        if dest.exists() and dest.read_bytes() != content:
            raise FileExistsError(f"已有不同结果，请另选输出目录 {dest}")
    for name, content in files.items():
        dest = args.out / name
        if not dest.exists():
            with dest.open("xb") as stream:
                stream.write(content)
    print(json.dumps(stats["配对"], ensure_ascii=False))


if __name__ == "__main__":
    main()
