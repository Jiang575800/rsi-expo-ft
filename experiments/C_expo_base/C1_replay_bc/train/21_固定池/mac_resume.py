"""只在用户的 Mac 登录会话运行。与旧同步器互斥，跨关机补齐实验结果。"""

import fcntl
import json
import os
import subprocess
import time
from pathlib import Path

import sync_progress as s

LABEL = "local.experiments.rsi-task5-20261218"
HOME = Path.home()
BASE = HOME / "Library/Application Support" / LABEL
PLIST = HOME / "Library/LaunchAgents" / (LABEL + ".plist")
DONE = BASE / "同步完成.json"


def emit(text):
    print(s.clock(time.time()), text, flush=True)


def retire():
    # 仅停用本次创建的临时任务。保留验收记录和启动配置。
    backup = BASE / (LABEL + ".plist")
    if PLIST.is_file():
        if PLIST.read_bytes() != backup.read_bytes():
            raise ValueError("启动项已改变")
        PLIST.rename(BASE / (LABEL + ".retired.plist"))
    if (BASE / (LABEL + ".retired.plist")).exists():
        emit("飞书补同步已回读，停用本次登录任务")
        subprocess.run(
            ["/bin/launchctl", "bootout", f"gui/{os.getuid()}/{LABEL}"],
            timeout=10,
            check=True,
        )


def backup():
    for name in ("last.txt", "pending-progress.json"):
        f = s.CACHE / name
        if f.exists():
            s.atomic_text(BASE / name, f.read_text())


def restore():
    for name in ("last.txt", "pending-progress.json"):
        dest = s.CACHE / name
        if not dest.exists() and (BASE / name).is_file():
            s.atomic_text(dest, (BASE / name).read_text())


def final_ready(z):
    if z["alive"] or not (z["expired"] or z["state"]["stage"] in ("截止", "预算收尾")):
        return False
    return z.get("watchdog", {}).get("action") == "final" and any(
        x["label"] == "本轮收尾" for x in z["notices"]
    )


def run():
    if DONE.exists():
        retire()
        return
    with (
        (s.CACHE / "watch.lock").open("a") as lock,
        (s.CACHE / "run.lock").open("a") as tx,
    ):
        try:
            for f in (lock, tx):
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            # 首次交接先在登录服务的真实环境中验证两个客户端能否读取。
            if not (BASE / "预检.json").exists():
                s.guard()
                doc = s.read()
                z = s.fetch()
                s.atomic_text(
                    BASE / "预检.json",
                    json.dumps(
                        dict(
                            rev=doc["revision_id"],
                            utc=z["utc"],
                            watch=z["watchdog"]["action"],
                        )
                    ),
                )
                emit("本机登录服务可读取飞书和训练进度。检测到原同步器，本次未写入。")
            return
        restore()
        z = s.fetch()
        s.atomic_text(s.CACHE / "snapshot.json", json.dumps(z, ensure_ascii=False))
        emit(s.status(z))
        if z["expired"] and not final_ready(z) and z["utc"] < s.STOP:
            emit("等待服务器完成最后一次核验")
            return
        try:
            s.sync(z)
        finally:
            backup()
        if not final_ready(z):
            return
        doc = s.read()
        if not all(doc["content"].count(t) == 1 for _, t, _ in s.make_items(z)):
            raise ValueError("有待复核的实验条目")
        if s.html.unescape(s.match(doc, "实时进度｜").group(2)) != s.status(z):
            raise ValueError("收尾段未通过回读")
        s.atomic_text(
            DONE,
            json.dumps(
                dict(rev=doc["revision_id"], utc=z["utc"], checks=len(s.make_items(z)))
            ),
        )
    retire()


if __name__ == "__main__":
    os.umask(0o077)
    try:
        run()
    except Exception as exc:
        emit(f"补同步待重试，{type(exc).__name__}")
        raise SystemExit(1) from None
