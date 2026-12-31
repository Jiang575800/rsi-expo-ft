"""Mac 本机按既有飞书身份补同步，只读远端，独立于科研执行。"""

import os, sys, time, json, html, fcntl, subprocess, re, shutil, plistlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
if not (HERE / "sync_progress.py").exists():
    sys.path.insert(0, str(HERE.parent / "任务5固定池-20261216"))
import sync_progress as s

LABEL = "local.experiments.rsi-q72-1217"
BASE = Path.home() / "Library/Application Support" / LABEL
PLIST = Path.home() / "Library/LaunchAgents" / (LABEL + ".plist")
DONE = BASE / "同步完成.json"


def fetch():
    text = s.cmd(
        [
            "bohr",
            "trisol",
            "train",
            "exec",
            s.JOB,
            "--team",
            "__RSI_TEAM_PRIMARY__",
            "--",
            "bash",
            "-c",
            "cd /trisol/output/rsi-task5-q72-1217 && python3 -B qbulletin.py",
        ]
    )
    z = json.loads(text.splitlines()[0])
    if not z["heading"].startswith("实时进度｜") or any(
        not re.fullmatch(r"【Q72·[\w]+】", t) or len(x) > 820 for _, t, x in z["items"]
    ):
        raise ValueError("意外摘要")
    if len({t for _, t, x in z["items"]}) != len(z["items"]):
        raise ValueError("重复标记")
    if re.search(r"https?://|Bearer |[a-zA-Z0-9_-]{36,}", str(z)):
        raise ValueError("不允许同步外部链接或长标识符")
    return z


def sync(preview=False):
    with (s.CACHE / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        s.guard()
        doc = s.read()
        s.validate_original(doc)
        s.match(doc, "本轮记录｜")
        z = fetch()
        entries = z["items"]
        value = z["heading"]
        missing = [(k, v) for _, k, v in entries if k not in doc["content"]]
        print(
            s.clock(z["utc"]),
            "版本",
            doc["revision_id"],
            "待补",
            len(missing),
            "共",
            len(entries),
            value,
            flush=True,
        )
        if preview:
            return
        while missing:
            batch = missing[-8:]
            missing = missing[:-8]
            xml = "".join(
                "<p><b>" + html.escape(k) + "</b>" + html.escape(v) + "</p>"
                for k, v in batch
            )
            doc = s.patch(doc, "block_insert_after", xml, [k for k, v in batch])
        if html.unescape(s.match(doc, "实时进度｜").group(2)) != value:
            doc = s.patch(
                doc, "block_replace", "<p>" + html.escape(value) + "</p>", [value]
            )
        assert all(doc["content"].count(k) == 1 for _, k, _ in entries)
        assert html.unescape(s.match(doc, "实时进度｜").group(2)) == value
        if BASE.is_dir():
            summary = dict(版本=doc["revision_id"], 条目数=len(entries), 时间=z["utc"])
            s.atomic_text(BASE / "回读.json", json.dumps(summary, ensure_ascii=False))
            if (
                z["closed"]
                and time.time() - z["utc"] > 90
                and any("第72小时" in t for _, t, _ in entries)
            ):
                s.atomic_text(DONE, json.dumps(summary, ensure_ascii=False))


def install():
    if PLIST.exists() or BASE.exists():
        raise FileExistsError("已安装或留存")
    BASE.mkdir(mode=0o700)
    for f in (Path(__file__), Path(s.__file__)):
        shutil.copyfile(f, BASE / f.name)
    args = dict(
        Label=LABEL,
        ProgramArguments=[sys.executable, "-B", "-u", str(BASE / "qsync.py")],
        WorkingDirectory=str(BASE),
        EnvironmentVariables=dict(
            PATH="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
        ),
        RunAtLoad=True,
        StartInterval=1200,
        StandardOutPath=str(BASE / "sync.log"),
        StandardErrorPath=str(BASE / "errors.log"),
        ProcessType="Background",
    )
    data = plistlib.dumps(args)
    (BASE / PLIST.name).write_bytes(data)
    with PLIST.open("xb") as o:
        o.write(data)
    subprocess.run(["/usr/bin/plutil", "-lint", str(PLIST)], check=True)
    subprocess.run(
        ["/bin/launchctl", "bootstrap", f"gui/{os.getuid()}", str(PLIST)], check=True
    )


def retire():
    if PLIST.exists() and PLIST.read_bytes() == (BASE / PLIST.name).read_bytes():
        PLIST.rename(BASE / "停用.plist")
        subprocess.run(
            ["/bin/launchctl", "bootout", f"gui/{os.getuid()}/{LABEL}"],
            timeout=8,
            check=True,
        )


if __name__ == "__main__":
    os.umask(0o077)
    try:
        if "--install" in sys.argv:
            install()
        else:
            if not DONE.exists():
                sync("--preview" in sys.argv)
            if DONE.exists():
                retire()
    except BlockingIOError:
        pass
    except Exception as exc:
        print("待核验", type(exc).__name__, exc.__traceback__.tb_lineno, flush=True)
        raise SystemExit(1) from None
