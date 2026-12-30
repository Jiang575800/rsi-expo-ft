"""只发布下一项有预算且可比的实验。由已持锁的 q72 调用，不自行启动训练。"""

import json, time, hashlib, math, datetime, os, fcntl, traceback
from pathlib import Path
from qcheck_noise import summarize

R = Path(__file__).resolve().parent
PLAN = "75985fed62e641a9ecc85218fc65a79ba1d894c217562d6ef767edba9db430d0"
PRE = [
    "001_native16",
    "002_repeat",
    "003_reload",
    "004_native",
    "005_ones",
    "006_resume",
]
PRIOR = ["007_scores", "008_masks", "009_branch"]
IDS = list(range(20, 50))
HARD = ("L", "H", "R", "R2", "Q1", "Q2", "Q3", "Q4", "Q5")


def read(path):
    return json.loads(path.read_text())


def hashfile(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def require(v, msg):
    if not v:
        raise ValueError(msg)


def save(p, x):
    tmp = p.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(x, ensure_ascii=False, allow_nan=False, indent=2))
    tmp.replace(p)


def now():
    return datetime.datetime.now(
        datetime.timezone(datetime.timedelta(hours=8))
    ).isoformat(timespec="seconds")


def screen(b, l, r):
    gap = l - max(b, r)
    return "复核" if gap >= 2 else "试探" if gap >= -2 else "否定"


def gate(triples, long):
    # 三元组始终为原样、定向、随机
    return (
        len(triples) == 2
        and all(l > max(b, r) for b, l, r in triples)
        and min(sum(t[1] - t[i] for t in triples) for i in (0, 2)) >= 6
        and long[1] >= max(long[0], long[2])
    )


def code(arm, seed, end):
    return f"100_{arm}_{seed}_{end}"


class Plan:
    def __init__(self, root):
        self.r = root
        self.dir = root / "decisions"
        self.dir.mkdir(exist_ok=True)
        self.q = root / "queue"
        self.a = root / "receipts"
        self.b = read(root / "budget.json")
        self.left = int(self.b["final"] - time.time())
        self.done = {
            p.name.split(".")[0]: read(p) for p in sorted(self.a.glob("*.ok.json"))
        }
        self.ev = {
            "已完成": list(self.done),
            "最近运行秒": {k: v["seconds"] for k, v in self.done.items()},
        }
        self.gaps = "固定初态，种子内配对。执行排序与 BC 监督价值分别判定。"
        self.cost = {130: 3600, 260: 5400, 520: 8450}
        self.failed = []
        for p in sorted(self.q.glob("*.json")):
            if p.stem in self.done or p.with_suffix(".skip").exists():
                continue
            n = min(3, read(p).get("tries", 2))
            k = p.stem + ("_r" + str(n - 1) if n > 1 else "")
            if (self.a / (k + ".result.json")).exists():
                self.failed.append(p.stem)
        self.ev["耗尽重试"] = self.failed
        self.actions = []

    def record(self, choice, why=None):
        x = {
            "决策": choice,
            "证据": self.ev,
            "不确定性": why or self.gaps,
            "候选": self.actions,
            "规划程序": hashfile(Path(__file__)),
        }
        key = hashlib.sha256(
            json.dumps(x, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()[:16]
        p = self.dir / "最新.json"
        if not p.is_file() or read(p).get("编号") != key:
            x.update(
                时间=now(),
                剩余秒=max(0, int(self.b["end"] - time.time())),
                训练剩余秒=max(0, self.left),
                编号=key,
            )
            out = self.dir / (str(time.time_ns()) + "-" + key + ".json")
            save(out, x)
            save(p, x)
            print(x["时间"], key, choice, flush=True)

    def put(self, k, s):
        p = self.q / (k + ".json")
        if p.exists():
            old = read(p)
            for key in (
                "script",
                "arm",
                "seed",
                "end",
                "args",
                "expect",
                "env",
                "requires",
            ):
                require(old.get(key) == s.get(key), "已有队列配置冲突 " + k)
        else:
            save(p, s)

    def validate(self, k, script):
        rec = self.done[k]
        require(
            rec["ok"]
            and rec["rc"] == 0
            and rec["key"] == k
            and rec["plan"] == PLAN
            and rec["script"] == script
            and rec["sha"] == hashfile(self.r / script),
            "回执、清单或代码版本不符 " + k,
        )
        return rec

    def preflight(self):
        missing = [k for k in PRE if k not in self.done]
        self.ev["待验收"] = missing
        if missing:
            self.record(
                "可比性验收未齐，独立的冻结评分和分支复算可按序推进。"
                + ("已隔离故障，需云端核查。" if self.failed else "")
            )
            return False
        for i, k in enumerate(PRE):
            self.validate(
                k,
                "fixed_bc.py"
                if i == 0
                else "qcheck_eval.py"
                if i < 3
                else "qcheck_bc.py",
            )
        x = summarize(self.r / "checks/v1")
        self.ev["验收"] = {
            k: x[k]
            for k in [
                "可做固定池筛查",
                "可跨进程接续固定池",
                "建议",
                "进程内",
                "两次重载间",
                "独立原入口对比",
            ]
        }
        if not (self.dir / "验收.json").exists():
            save(self.dir / "验收.json", x)
        if not x["可做固定池筛查"]:
            self.record(
                "暂缓 BC 晋级。" + x["建议"] + "独立推进 Q 输入、排序和执行价值审计。"
            )
            return False
        return True

    def masks(self):
        if not all(k in self.done for k in PRIOR[:2]):
            self.record("按同轨迹同阶段整块匹配，等待快检、冻结 Q 全量评分和曝光核账。")
            return False
        self.validate(PRIOR[0], "qscore.py")
        self.validate(PRIOR[1], "qmask.py")
        a = read(self.r / "qscore_audit.json")
        m = read(self.r / "qmasks.json")
        s = m["summary"]
        require(
            a["contract"] == read(self.r / "qscore32.json")["contract"]
            and a["n"] == 435
            and a["episodes"] == 13
            and a["near_tie_fraction"] < 1
            and a["strata_ranging"] > 0,
            "评分无有效覆盖",
        )
        require(
            m["plan_sha"] == PLAN
            and m["code_sha"] == hashfile(self.r / "qmask.py")
            and m["score_sha"] == hashfile(self.r / "qscore.json") == a["blocks_sha"],
            "清单或评分版本不符",
        )
        require(
            0 < s["实际剂量"] <= 0.20000001
            and s["配平层数"] > 0
            and s["每轮在线位置"] == 21520,
            "曝光无效",
        )
        ar = s["分组"]
        require(
            ar["L"]["曝光加权分位"] < ar["H"]["曝光加权分位"]
            and len({ar[k]["曝光"] for k in HARD}) == 1,
            "定向组未区分或曝光不等",
        )
        require(
            len(
                {
                    json.dumps(m["seeds"][str(i)]["R"], sort_keys=True)
                    for i in [42, 142, 242]
                }
            )
            == 3,
            "随机掩码重复",
        )
        self.ev["有效剂量"] = {
            k: s[k]
            for k in (
                "实际剂量",
                "配平层数",
                "总层数",
                "可评分曝光率",
                "每轮屏蔽曝光数",
                "阶段",
            )
        }
        self.ev["同层近并列率"] = a["near_tie_fraction"]
        self.mask = m
        if PRIOR[2] in self.done:
            self.validate(PRIOR[2], "qscore_branch.py")
            z = read(self.r / "qscore_branch.json")
            require(
                z["contract"] == a["contract"] and z["exact_fingerprints"] == 642,
                "分支还原不完整",
            )
            self.ev["执行分支"] = {
                k: z["main"][k]
                for k in ("discordant", "correct_discordant", "direction_discordant")
            }
        else:
            self.ev["执行分支"] = "独立检验待完成，不作为 BC 有效证据。"
        return True

    def audit(self):
        fixed = {}
        per = {}
        costs = {}
        self.results = {}
        for k in self.done:
            if not k.startswith("100_"):
                continue
            d = self.validate(k, "qtrain.py")
            spec = d["spec"]
            arm, seed, end = spec["arm"], spec["seed"], spec["end"]
            require(k == code(arm, seed, end), "分组错误")
            f = self.r / "runs" / d["name"]
            p = read(f / "预检.json")
            q = read(f / "完成.json")
            h = q["屏蔽"]
            require(
                q["更新"] == end
                and q["Q与编辑器及温度更新"] == [0] * 4
                and p["评估初态"] == IDS
                and p["训练批量"] == 65
                and p["训练种子"] == q["训练种子"] == seed
                and p["评估种子"] == 42
                and p["清单散列"] == PLAN
                and h["屏蔽组"] == arm
                and p["屏蔽"] == h,
                "训练参数不一致",
            )
            require(h["训练总在线位置数"] == 21520 * (end // 130), "曝光量变动")
            if arm not in ("B", "E10"):
                require(
                    h["屏蔽清单散列"] == hashfile(self.r / "qmasks.json")
                    and h["在线全遮回退次数"] == 0,
                    "屏蔽版本错误或回退",
                )
                if arm in HARD:
                    require(
                        h["逐局逐阶段配平"]
                        and h["每轮屏蔽曝光数"]
                        == self.mask["summary"]["每轮屏蔽曝光数"],
                        "屏蔽未配平",
                    )
            for name in (
                "初始演员散列",
                "归一化散列",
                "训练在线动作散列",
                "代码散列",
                "基座",
                "初始LoRA散列",
            ):
                require(
                    fixed.setdefault(name, p[name]) == p[name], "公共起点不一致 " + name
                )
            require(
                per.setdefault((seed, end), p["行号摘要"]) == p["行号摘要"],
                "采样不一致",
            )
            scores = {}
            for step in (64, 130, 260, 520):
                if step > end:
                    continue
                z = read(f / f"评估-{step:03}.json")
                rows = z["逐局"]
                require(
                    z["更新"] == step
                    and z["训练种子"] == seed
                    and z["评估种子"] == 42
                    and z["组"] == d["name"]
                    and [t["初态"] for t in rows] == IDS
                    and all(0 < t["步"] <= 200 for t in rows)
                    and z["整任务成功"] == sum(r["整任务成功"] for r in rows),
                    "评估不一致",
                )
                require(
                    read(f / f"诊断-{step:03}.json")["LoRA散列"]
                    == q["LoRA散列"][str(step)],
                    "评估参数不一致",
                )
                scores[str(step)] = z["整任务成功"]
            self.results[k] = scores
            costs.setdefault(end, []).append(d["seconds"])
        self.ev["固定池各检查点成功数"] = self.results
        for end, times in costs.items():
            self.cost[end] = math.ceil(max(times[-6:]) + 30)
        for n in (260, 520):
            if n not in costs and 130 in costs:
                self.cost[n] = max(
                    self.cost[n],
                    math.ceil(self.cost[130] * (1.65 if n == 260 else 2.8)),
                )
        self.ev["单组估计秒"] = self.cost

    def group(self, arms, seed, end, goal):
        pending = [a for a in arms if code(a, seed, end) not in self.done]
        if not pending:
            return True
        self.actions = [code(a, seed, end) for a in pending]
        reserve = math.ceil(1.20 * len(pending) * self.cost[end])
        self.ev["本组余项含余量秒"] = reserve
        if self.left < reserve:
            self.record("预算不足覆盖全部对照，停止新增该档，转复算与收尾。" + goal)
            return False
        available = [
            a
            for a in pending
            if code(a, seed, end) not in self.failed
            and not (self.q / (code(a, seed, end) + ".skip")).exists()
        ]
        if not available:
            self.record("本轮故障已隔离，待云端按原条件修复，缺组不得晋级。" + goal)
            return False
        arm = available[0]
        k = code(arm, seed, end)
        req = PRE + ([] if arm in ("E10", "B") else PRIOR[:2])
        files = ["qmask.py"] + (
            [] if arm in ("E10", "B") else ["qscore.json", "qmasks.json"]
        )
        job = dict(
            script="qtrain.py",
            native=True,
            seed=seed,
            arm=arm,
            end=end,
            files=files,
            requires=req,
            expect="runs/{name}/完成.json",
            timeout=max(7200, 2 * self.cost[end]),
            tries=2,
            estimate=self.cost[end],
            reserve=reserve,
        )
        self.record(goal + f" 当前组 {k}，仅采用训练进程内评估。")
        self.put(k, job)
        return False

    def scores(self, arms, seed, end, step):
        return tuple(self.results[code(a, seed, end)][str(step)] for a in arms)

    def verify_rule(self, rule, random):
        arms = ("B", rule, random)
        first = self.scores(arms, 42, 130, 130)
        v = screen(*first)
        self.ev[rule + "初筛"] = {"次序": arms, "成功": first, "判定": v}
        if v == "否定":
            return False
        # 固定各臂一次跑到底，避免重载误差。预算不足时优先同档260，有效门不变。
        config = self.dir / (rule + "复核档.json")
        if not config.exists():
            full = sum(
                self.cost[n]
                for seed, n in ((142, 520), (242, 260))
                for arm in arms
                if code(arm, seed, n) not in self.done
            )
            long = 520 if math.ceil(1.2 * full) <= self.left else 260
            if (
                rule == "S"
                and code("B", 142, 260) in self.done
                and code("B", 142, 520) not in self.done
            ):
                long = 260
            save(
                config,
                dict(
                    选择=long,
                    时间=now(),
                    完整复核预算秒=math.ceil(1.2 * full),
                    训练剩余秒=self.left,
                ),
            )
        end = read(config)["选择"]
        if not self.group(
            arms,
            142,
            end,
            rule
            + " 初筛"
            + v
            + "。固定起点和监督曝光，142 各臂连续运行，按共同 260 步判断。",
        ):
            return None
        t1 = self.scores(arms, 142, end, 260)
        if v == "试探" and t1[1] <= max(t1[0], t1[2]):
            self.ev[rule + "复核"] = "试探未同时超过两对照，不进入在线。"
            return False
        if not self.group(
            arms, 242, 260, rule + " 复核，检验独立种子与独立随机清单能否重复增益。"
        ):
            return None
        t2 = self.scores(arms, 242, 260, 260)
        if end < 520:
            self.record(
                "仅完成共同 260，缺少 142 的 520 同期三臂证据。禁止在线放大，转复测。"
            )
            return None
        t3 = self.scores(arms, 142, 520, 520)
        passed = gate([t1, t2], t3)
        self.ev[rule + "复核"] = {
            "次序": arms,
            "142_260": t1,
            "242_260": t2,
            "142_520": t3,
            "正常场景通过": passed,
        }
        if not passed:
            return False
        # 必须有对应受扰回执，在线成熟状态恢复及有效曝光由 qonline 独立验收。
        if "009_branch" not in self.done:
            self.record(
                "正常场景过门，执行分支尚未核实。待补分支及受扰验证，禁止启动在线。"
            )
            return None
        flag = self.dir / ("待受扰_" + rule + ".json")
        if not flag.exists():
            save(
                flag,
                dict(
                    时间=now(),
                    方向=rule,
                    对照=random,
                    预检=self.ev[rule + "复核"],
                    训练回执={
                        code(a, seed, n): self.done[code(a, seed, n)]["name"]
                        for a in arms
                        for seed, n in ((142, 520), (242, 260))
                    },
                ),
            )
        self.record("正常场景通过，先按锁定快照做受扰恢复复核，严禁据此直接启动在线。")
        return None

    def decide(self):
        if self.left <= 0:
            self.record(
                "进入收尾窗口，停止新增训练。复算配对结果、阶段变化、阴性和缺失证据。"
            )
            return
        require(hashfile(self.r / "plan.json") == PLAN, "固定池已改变")
        if not self.preflight():
            return
        if not self.masks():
            if any(k in self.failed for k in PRIOR[:2]):
                self.audit()
                if self.group(
                    ("B", "E10"),
                    42,
                    130,
                    "评分不可用，先独立检查专家曝光和在线总监督效应。",
                ):
                    self.record(
                        "已完成不依赖评分的曝光对照。需要云端修复冻结评分，不用旧组替代。"
                    )
            return
        self.audit()
        if not self.group(
            ("B", "L", "R", "H"),
            42,
            130,
            "主检验，低分屏蔽能否同时超过原样和配平随机。高分仅作反向诊断。",
        ):
            return
        if self.verify_rule("L", "R") is not False:
            return
        b, l, r, h = self.scores(("B", "L", "R", "H"), 42, 130, 130)
        self.gaps = "主方向未通过，补充试验单列。不能通过反复更换阈值宣称 Q 有效。"
        # 预设260门槛仍有效。142 的后期变化仅触发独立诊断，禁止在线晋级。
        t = ("B", "L", "R")
        if all(
            code(a, 142, 520) in self.results and code(a, 242, 260) in self.results
            for a in t
        ):
            mid = self.scores(t, 142, 520, 260)
            late = self.scores(t, 142, 520, 520)
            if mid[1] <= max(mid[0], mid[2]) and late[1] >= max(late[0], late[2]) + 3:
                if not self.group(
                    t,
                    242,
                    520,
                    "142 在 260 未优于两对照、520 领先至少三局。追加种子 242 三臂各从头连续 520 步，独立核查晚期变化，不改变原晋级。",
                ):
                    return
                repeated = self.scores(t, 242, 520, 260)
                self.ev["晚期探索"] = {
                    "次序": t,
                    "原242_260": self.scores(t, 242, 260, 260),
                    "连续242_260": repeated,
                    "连续242_520": self.scores(t, 242, 520, 520),
                    "重复前缀不作新种子": True,
                }
                for arm in t:
                    d = [
                        self.r / "runs" / self.done[code(arm, 242, n)]["name"]
                        for n in (260, 520)
                    ]
                    self.ev["晚期探索"][arm] = {
                        str(i): {
                            "参数相同": len(
                                {read(j / f"诊断-{i:03}.json")["LoRA散列"] for j in d}
                            )
                            == 1,
                            "逐局翻转": sum(
                                a["整任务成功"] != b["整任务成功"]
                                for a, b in zip(
                                    *(read(j / f"评估-{i:03}.json")["逐局"] for j in d),
                                    strict=True,
                                )
                            ),
                        }
                        for i in (64, 130, 260)
                    }
                try:
                    from qextension import checks

                    if not checks(self):
                        return
                except Exception as exc:
                    self.ev["补充复测异常"] = type(exc).__name__ + " " + str(exc)[:150]
                    save(
                        self.dir / "复测异常.json",
                        {"异常": self.ev["补充复测异常"], "需要云端复核": True},
                    )
        if not self.group(
            ("R2", "E10"),
            42,
            130,
            "检查随机清单重叠和相同专家起点下的在线监督效应，补充对照不改变主门槛。",
        ):
            return
        common = l > b and r > b and abs(l - r) <= 2
        degraded = max(l, h) < b
        trend = l > r or l > h
        if common:
            if not self.group(
                ("R2", "E10"),
                42,
                130,
                "定向与随机同升，检验随机清单效应与在线总监督效应。",
            ):
                return
        if degraded:
            if not self.group(
                ("S", "P"),
                42,
                130,
                "高低分硬屏蔽均退化。比较有下限的软权重与层内置换权重，沿用同期 B。",
            ):
                return
            if self.verify_rule("S", "P") is not False:
                return
        if trend and not common:
            if not self.group(
                ("Q1", "Q2", "Q3", "Q4", "Q5"),
                42,
                130,
                "按五个预登记分位等曝光诊断有无单调关系，与同期 B、R 同报。",
            ):
                return
            rank = self.scores(("Q1", "Q2", "Q3", "Q4", "Q5"), 42, 130, 130)
            self.ev["分位诊断"] = rank
            if rank[0] > rank[-1] and sum(x >= y for x, y in zip(rank, rank[1:])) >= 3:
                if not self.group(
                    ("B", "R", "Q1", "Q2", "Q3", "Q4", "Q5"),
                    342,
                    130,
                    "独立种子复核分位顺序，不能据此改主规则。",
                ):
                    return
        for seed in (42, 342, 442):
            if not self.group(
                ("B", "L", "R", "H", "R2", "E10"),
                seed,
                130,
                "核验阴性证据、反向效应、第二随机清单及等专家起点对照，不重开晋级。",
            ):
                return
        if not degraded:
            for seed in (42, 342, 442):
                if not self.group(
                    ("S", "P"),
                    seed,
                    130,
                    "检查二值屏蔽是否损失必要恢复动作，软权重与打乱权重仅做补充诊断。",
                ):
                    return
        for seed in (542, 642):
            if not self.group(
                ("B", "L", "R", "R2", "E10"),
                seed,
                260,
                "跨检查点复核短测阴性，区分过拟合和一般重加权，禁止直接放大。",
            ):
                return
        self.record(
            "固定池预登记补充对照完成。云端按阶段差异推进同状态受扰复测、独立分支与残余混杂核查。"
        )


def main(root=R):
    if (root / "STOP").exists() or (root / "PAUSE").exists():
        return
    with (root / "qplan.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        p = Plan(root)
        try:
            p.decide()
        except Exception as exc:
            p.record(
                "已阻止新增晋级，需云端排查。独立验收和冻结评分可继续。",
                type(exc).__name__ + " " + str(exc)[:180],
            )
            err = p.dir / "排查.txt"
            trace = traceback.format_exc()
            if not err.exists() or err.read_text() != trace:
                err.write_text(trace)


if __name__ == "__main__":
    os.umask(0o077)
    try:
        main()
    except BlockingIOError:
        pass
    except Exception:
        traceback.print_exc()
