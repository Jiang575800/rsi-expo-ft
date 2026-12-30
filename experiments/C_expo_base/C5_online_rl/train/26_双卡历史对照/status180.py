#!/usr/bin/env python3
"""只读查看任务 5 三组训练。只输出数值、预定义标签和文件时间，不回显日志。"""
import datetime as dt
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parent
BEIJING = dt.timezone(dt.timedelta(hours=8))
ARMS = {"freeze": "冻结 VLA", "original": "混合监督", "expert": "仅专家"}
POINTS = ("U000", "U032", "E060", "E120", "E180")


def number(value, default=None):
    return value if type(value) is int and value >= 0 else default


def read_json(path):
    try:
        data = json.loads(path.read_bytes())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def modified(*paths):
    latest = 0
    for path in paths:
        try:
            latest = max(latest, path.stat().st_mtime)
        except OSError:
            pass
    return dt.datetime.fromtimestamp(latest, BEIJING).isoformat(timespec="seconds") if latest else None


def process_exists(pid):
    if not number(pid):
        return None
    try:
        state = (Path("/proc") / str(pid) / "stat").read_bytes().rsplit(b") ", 1)[1]
        return state[:1] not in (b"Z", b"X")
    except FileNotFoundError:
        return False
    except (OSError, IndexError):
        return None


def gpu_status(ids):
    if not isinstance(ids, list) or len(ids) != 2 or any(number(i) is None for i in ids):
        ids = [0, 1]
    result = {i: None for i in ids}
    try:
        rows = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL, timeout=5, text=True,
        )
        for line in rows.splitlines():
            fields = [int(x) if x.strip().isdecimal() else None for x in line.split(",")]
            if len(fields) == 4 and fields[0] in result:
                result[fields[0]] = dict(zip(("已用MiB", "总量MiB", "利用率%"), fields[1:]))
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return result


def log_alerts(path):
    try:
        with path.open("rb") as f:
            f.seek(max(0, f.seek(0, 2) - 131072))
            tail = f.read().lower()
    except OSError:
        return []
    signals = {
        "存储不足": rb"no space left|disk quota exceeded",
        "内存不足": rb"out of memory|resource_exhausted|\boom\b",
        "数值异常": rb"non-finite|floatingpointerror",
        "进程异常": rb"traceback \(most recent call last\)|segmentation fault|fatal python error|^killed\b",
    }
    return [label for label, pattern in signals.items() if re.search(pattern, tail, re.M)]


def last_episode(path, alerts):
    last = {}
    try:
        with path.open("rb") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    if isinstance(row, dict) and number(row.get("completed_episodes")) is not None:
                        last = row
                except ValueError:
                    if line.endswith(b"\n"):
                        alerts.add("逐局记录有坏行")
    except FileNotFoundError:
        pass
    except OSError:
        alerts.add("逐局记录不可读")
    return last


def evaluations(run, files, alerts):
    results = {}
    for point in POINTS:
        scores = {}
        for mode, label in (("base", "VLA"), ("expo", "EXPO")):
            path = run / ("eval-" + point) / ("qonline-" + mode + ".json")
            data = read_json(path)
            if not data:
                continue
            files.append(path)
            rows, n, u = data.get("逐局"), number(data.get("整任务成功")), number(data.get("更新"))
            if (not isinstance(rows, list) or n is None or n > len(rows) or u is None
                    or data.get("基础策略") != (mode == "base")
                    or u != scores.get("更新", u) or (point.startswith("U") and u != int(point[1:]))):
                alerts.add(point + "评估记录不一致")
                continue
            scores.update({"更新": u, label: f"{n}/{len(rows)}"})
        if scores:
            results[point] = scores
    return results


def arm_status(arm):
    run, log = ROOT / "runs" / arm, ROOT / (arm + ".log")
    history, end = run / "episodes.jsonl", run / "training-summary.json"
    files = [history, end, log]
    alerts = set(log_alerts(log))
    row = last_episode(history, alerts)
    summary = read_json(end)
    if number(summary.get("completed_episodes"), 0) >= number(row.get("completed_episodes"), 0):
        row.update(summary)
    try:
        step = max((int(d.name) for d in (run / "checkpoints").iterdir()
                    if d.name.isdecimal() and d.is_dir()), default=None)
    except FileNotFoundError:
        step = None
    except OSError:
        step = None
        alerts.add("断点目录不可读")
    scores = evaluations(run, files, alerts)
    return {"已完成局数": number(row.get("completed_episodes"), 0),
            "外层更新": number(row.get("updates"), 0),
            "采集成功含预热": number(row.get("online_successes"), 0),
            "环境步": number(row.get("step"), 0), "最近模型步": step,
            "最后更新": modified(*files), "评估": scores, "异常线索": sorted(alerts)}


def report():
    status_file = ROOT / "queue-status.json"
    status = read_json(status_file)
    try:
        pid = int((ROOT / "queue.pid").read_text().strip())
    except (OSError, ValueError):
        pid = number(status.get("pid"))
    queue = {"进程存在": process_exists(pid), "最后心跳": modified(status_file)}
    if number(status.get("child")):
        queue["子进程存在"] = process_exists(status["child"])
    arm = status.get("arm", status.get("name"))
    if isinstance(arm, str) and arm in ARMS:
        queue["当前组"] = ARMS[arm]
    phase = status.get("phase")
    if isinstance(phase, str) and re.fullmatch(r"[\u4e00-\u9fff]{1,16}", phase):
        queue["阶段"] = phase
    return {"查询时间": dt.datetime.now(BEIJING).isoformat(timespec="seconds"),
            "队列": queue, "显卡": gpu_status(status.get("gpus")),
            "各组": {label: arm_status(arm) for arm, label in ARMS.items()}}


if __name__ == "__main__":
    print(json.dumps(report(), ensure_ascii=False, indent=2))
