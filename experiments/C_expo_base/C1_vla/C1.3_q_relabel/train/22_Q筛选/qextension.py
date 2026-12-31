"""只安排同进程复测、锁定布局与受扰复测，缺失重载结果不污染主实验。"""

import json, math
from pathlib import Path


def read(p):
    return json.loads(p.read_text())


def joint(seed, step, order):
    end = 520 if seed == 142 else step
    name = f"{seed}_{step}_{order}"
    req = [f"100_{a}_{seed}_{end}" for a in "BLR"]
    return (
        "071_joint_" + name,
        "qjoint.py",
        ["--seed", str(seed), "--step", str(step), "--order", order, "--attempt", "v1"],
        f"joint/v1/{name}/result.json",
        req,
        1350,
        2700,
        2,
    )


def pack(p, title, rows):
    rest = [r for r in rows if r[0] not in p.done]
    if not rest:
        return True
    if any(r[0] in p.failed or (p.q / (r[0] + ".skip")).exists() for r in rest):
        p.ev.setdefault("已隔离的复测", []).append(title)
        return True
    recent = [p.done[r[0]]["seconds"] for r in rows if r[0] in p.done and r[5] >= 600]
    reserve = math.ceil(
        1.2 * sum(max([row[5]] + recent) if row[5] >= 600 else row[5] for row in rest)
    )
    if reserve > p.left:
        p.ev.setdefault("无法完成的复测", []).append(title)
        return True
    k, script, args, expect, req, cost, timeout, tries = rest[0]
    if not (p.r / script).is_file() or not all(key in p.done for key in req):
        p.ev.setdefault("复测缺项", []).append(k)
        return True
    p.actions = [r[0] for r in rest]
    p.ev["本组余项含余量秒"] = reserve
    p.record(title + "。下一项 " + k + "，不得替代训练原评估或修改在线晋级。")
    p.put(
        k,
        dict(
            script=script,
            native=False,
            args=args,
            expect=expect,
            requires=req,
            estimate=cost,
            timeout=timeout,
            tries=tries,
            reserve=reserve,
        ),
    )
    return False


def checks(p):
    scores = [
        p.scores(("B", "L", "R"), seed, end, 260)
        for seed, end in ((142, 520), (242, 260))
    ]
    p.ev["原始结论"] = {
        "按142和242分别列出BLR": scores,
        "对两对照平均净胜": [
            sum(t[1] - t[i] for t in scores) / len(scores) for i in (0, 2)
        ],
        "未晋级": True,
    }
    stats = {}
    for name, rec in p.done.items():
        if name.startswith("071_joint_"):
            d = read(p.r / rec["spec"]["expect"])
            if (
                d["齐备"]
                and d["顺序"] in ("BLR", "RLB")
                and d["初态"] == list(range(20, 50))
            ):
                stats[name] = {
                    "同进程可用": d["同进程配对可用"],
                    "BLR成功": [d["本次同进程"][a]["成功"] for a in "BLR"],
                    "与原评估翻转": [
                        d["本次减原训练进程"][a]["逐局差异"]["成功翻转数"]
                        for a in "BLR"
                    ],
                }
    p.ev["同进程重载诊断"] = stats
    base = [f"100_{a}_{s}_{n}" for s, n in ((142, 520), (242, 260)) for a in "BLR"]
    prep = (
        "070_prepare",
        "qstress.py",
        ["--prepare"],
        "stress/准备.json",
        base,
        350,
        1200,
        2,
    )
    if not pack(p, "冻结额外布局和受扰试验方案，仅检查可复位性与起点指纹", [prep]):
        return False
    # 142 与 242 的260/520分别正序、反序两次，故障仅隔离该对。
    for step in (260, 520):
        for seed in (142, 242):
            if not pack(
                p,
                "评估随机性检查，同一进程加载三臂并交换次序独立重载",
                [joint(seed, step, o) for o in ("BLR", "RLB")],
            ):
                return False
    if "070_prepare" in p.done and (p.r / "qstress_final.py").exists():
        jobs = [
            (
                "072_lock",
                "qstress_final.py",
                ["--lock"],
                "stress/终验锁.json",
                base + ["070_prepare"],
                45,
                480,
                2,
            )
        ]
        for seed in (142, 242):
            for a in "BLR":
                jobs.append(
                    (
                        f"073_final_{seed}_{a}",
                        "qstress_final.py",
                        ["--seed", str(seed), "--arm", a],
                        f"stress/终验/{seed}_{a}/结果.json",
                        ["072_lock"],
                        900,
                        1800,
                        1,
                    )
                )
        jobs.append(
            (
                "074_compare",
                "qstress_final.py",
                ["--summarize"],
                "stress/终验/汇总.json",
                [r[0] for r in jobs[1:]],
                60,
                420,
                2,
            )
        )
        if not pack(
            p,
            "核验原 260 步三臂在未筛查布局、受扰与等时对照上的表现。各层独立报告",
            jobs,
        ):
            return False
        if jobs[-1][0] in p.done:
            p.ev["受扰与额外初态"] = "见 stress/终验/汇总.json，重载辅助复测"
    # 追加随机对照必须满足两个种子的晚期原记录及反序同进程均领先，不能凭单个检查点改变方向。
    if len(stats) == 8:
        late = [
            s["BLR成功"] for k, s in stats.items() if "_520_" in k and s["同进程可用"]
        ]
        t = p.ev["晚期探索"]["连续242_520"]
        if len(late) == 4 and all(l > max(b, r) for b, l, r in late + [t]):
            req = sum(f"100_R2_{s}_520" not in p.done for s in (142, 242))
            if 1.2 * req * p.cost[520] <= p.left:
                for seed in (142, 242):
                    if not p.group(
                        ("R2",),
                        seed,
                        520,
                        "两种子晚期同进程方向一致，固定第二份随机清单复核，不挑最好种子。",
                    ):
                        return False
    return True
