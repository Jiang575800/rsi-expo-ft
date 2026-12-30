"""从训练回执生成轻量汇总。绝不采集环境变量和终端全文。"""

import datetime
import json
import time
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent


def read(p):
    return json.loads(p.read_text())


def snapshot():
    state = read(ROOT / "status.json")
    path = ROOT / "巡检记录" / "状态.json"
    watchdog = read(path) if path.exists() else {}
    records = []
    for d in sorted(
        (ROOT / "runs").glob("E*"),
        key=lambda p: (
            ((ROOT / (p.name + ".log")) if (ROOT / (p.name + ".log")).exists() else p)
            .stat()
            .st_mtime
        ),
    ):
        if not d.is_dir():
            continue
        trace = d / "更新.jsonl"
        updates = []
        for line in trace.read_text().splitlines() if trace.exists() else []:
            try:
                updates.append(json.loads(line))
            except json.JSONDecodeError:
                break
        row = {
            "name": d.name,
            "updates": len(updates),
            "median": round(median(x["训练秒"] for x in updates), 2)
            if updates
            else None,
            "checked": (d / "预检.json").exists(),
            "done": (d / "完成.json").exists(),
            "checks": [],
        }
        for f in sorted(d.glob("诊断-*.json")):
            doc = read(f)
            n = doc["step"]
            ev = d / f"评估-{n:03d}.json"
            rec = {"step": n, "loss": doc["loss"], "time": int(f.stat().st_mtime)}
            if doc["grad"]:
                rec["grad"] = {
                    k: [v["mean"], v["negative_fraction"], v["n"]]
                    for k, v in doc["grad"]["all"].items()
                }
                rec["phase"] = {
                    k: v["demo_online"]["mean"]
                    for k, v in doc["grad"]["by_phase"].items()
                }
            if ev.is_file():
                x = read(ev)
                assert len(x["逐局"]) == 30 and [y["初态"] for y in x["逐局"]] == list(
                    range(20, 50)
                )
                times = [z["入屉"] for z in x["逐局"] if z["入屉"] is not None]
                rec.update(
                    success=x["整任务成功"],
                    inside=x["曾入屉"],
                    med=median(times) if times else None,
                    time=int(ev.stat().st_mtime),
                )
            row["checks"].append(rec)
        records.append(row)
    notices = []
    for f in [
        ROOT / "decision.json",
        *ROOT.glob("choice*.json"),
        *ROOT.glob("延时*.json"),
        *ROOT.glob("跨种子复核*.json"),
        *(ROOT / "巡检记录").glob("自动巡检*.json"),
        *ROOT.glob("round*.json"),
        ROOT / "tail.json",
    ]:
        if f.is_file():
            body = read(f)
            notices.append(
                {"label": f.stem, "time": f.stat().st_mtime, "text": body["text"]}
            )
            if f.stem == "decision":
                for label, key in [
                    ("首轮配对得失", "contrasts"),
                    ("长训损失变化", "curves"),
                ]:
                    if key in body:
                        notices.append(
                            {
                                "label": label,
                                "time": f.stat().st_mtime - 0.002,
                                "text": body[key],
                            }
                        )
    deadline = datetime.datetime(
        2026, 12, 18, 4, tzinfo=datetime.timezone.utc
    ).timestamp()
    if (
        state["stage"] in ("预算收尾", "截止")
        or time.time() >= deadline
        or watchdog.get("action") == "final"
    ):
        completed = [r for r in records if r["done"]]
        end = "共完成 " + str(len(completed)) + " 组训练。"
        for r in completed:
            last = r["checks"][-1]
            arm, seed, stop, *_retry = r["name"].split("_")
            end += f"{arm} 种子 {seed} 更新 {stop} 次，完成 {last['success']}/30、入屉 {last['inside']}/30。"
        end += "只在相同更新点和匹配种子间比较。未完成的组仅保留已核验的中间评估。"
        notices.append({"label": "本轮收尾", "time": time.time(), "text": end})
    proc = Path("/proc") / str(state["pid"])
    try:
        alive = str(ROOT / "controller.py").encode() in (
            proc / "cmdline"
        ).read_bytes().split(b"\0")
    except (FileNotFoundError, ProcessLookupError):
        alive = False
    return {
        "state": state,
        "alive": alive,
        "watchdog": watchdog,
        "runs": records,
        "notices": notices,
        "utc": int(time.time()),
        "expired": time.time() >= deadline
        or watchdog.get("action") == "final"
        and state["stage"] not in ("预算收尾", "截止"),
    }


if __name__ == "__main__":
    print(json.dumps(snapshot(), ensure_ascii=False, separators=(",", ":")))
