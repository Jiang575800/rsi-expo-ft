"""本地限时同步。飞书身份只在本机使用，远端只返回项目汇总。"""

import datetime
import fcntl
import html
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

TZ = datetime.timezone(datetime.timedelta(hours=8))
DOC = os.environ.get("RSI_LARK_DOC", "")
JOB = "__RSI_JOB_PRIMARY__"
CACHE = Path.home() / "Library/Caches/rsi-task5-fixed-1216"
CACHE.mkdir(mode=0o700, parents=True, exist_ok=True)
STOP = datetime.datetime(2026, 12, 18, 12, 12, tzinfo=TZ).timestamp()
CLI = ["lark-cli", "--profile", os.environ.get("RSI_LARK_PROFILE", "")]


def cmd(args, data=None):
    p = subprocess.run(args, capture_output=True, input=data, text=True, timeout=90)
    if p.returncode:
        raise RuntimeError(f"{args[0]} 返回 {p.returncode}，已保留远端结果。")
    return p.stdout


def lark(*args, data=None):
    if not DOC or not CLI[-1] or not os.environ.get("RSI_LARK_USER"):
        raise RuntimeError("未配置文档、身份和账号，已跳过外部同步")
    body = json.loads(cmd(CLI + list(args) + ["--as", "user"], data))
    if body.get("identity") != "user" or body.get("ok", True) is not True:
        raise ValueError("飞书回执异常")
    return body


def guard():
    d = lark("whoami")
    if (
        not __debug__
        or d.get("available") is not True
        or d["onBehalfOf"]["userName"] != os.environ["RSI_LARK_USER"]
    ):
        raise ValueError("飞书用户身份未通过核验")


def read():
    doc = lark("docs", "+fetch", "--doc", DOC, "--detail", "with-ids")["data"][
        "document"
    ]
    assert "长程任务训练掉点排查与实验进度" in doc["content"]
    return doc


def fetch():
    remote = [
        "bohr",
        "trisol",
        "train",
        "exec",
        JOB,
        "--team",
        "__RSI_TEAM_PRIMARY__",
        "--",
    ]
    root = "/trisol/output/rsi-task5-fixed-1216/"
    try:
        raw = cmd(remote + ["python3", "-B", root + "report.py"])
        z = json.loads(raw.splitlines()[0])
    except (OSError, RuntimeError, ValueError, IndexError, subprocess.TimeoutExpired):
        raw = cmd(remote + ["cat", root + "巡检记录/待同步.json"])
        z = json.loads(raw.splitlines()[0])
        if z["watchdog"]["action"] != "final" and abs(time.time() - z["utc"]) > 240:
            raise RuntimeError("远端快照过旧，等待下次同步")
    return z


def atomic_text(path, value):
    tmp = path.with_suffix(".partial")
    tmp.write_text(value)
    tmp.replace(path)


def clock(t):
    return datetime.datetime.fromtimestamp(t, TZ).strftime("%m月%d日 %H:%M")


def make_items(z):
    out = []

    def put(label, body, t):
        out.append((t, "【" + label + "】", body))

    put(
        "划分核验",
        "25 条专家训练轨迹、13 条在线训练轨迹与 19 条留出轨迹逐位核验无交叉。旧清单中的 1,111 个专家验证窗已在所有组同步替换。E2 接近、近物、搬运、关屉每轮起点数为 572、316、592、672，E5 为 526、256、587、783。每类固定损失抽 36 个窗，覆盖所有留出轨迹。",
        1,
    )
    put(
        "动作分歧",
        "只看训练池。按同阶段与状态距离分箱校正，10 步窗中专家对专家、在线对专家、在线对在线的平移指令距离依次为 0.341、0.417、0.420，旋转为 0.092、0.091、0.093，夹爪异号率为 5.49%、9.58%、7.66%。近物阶段夹爪异号率为 11.83%、27.08%、23.75%。在线对专家共有 2,083 个完整起点，1,661 个进入共同距离区间。物理状态近邻只能筛查分歧，未证明动作有害。",
        2,
    )
    put(
        "决策口径",
        "以 130、260、520 次为整轮。若 E5 至少两轮比 E2 多成功 3 局且终点未反向，优先 E3、E4。否则检查各组 130 到 520 次同一来源的训练损失下降至少 3%、对应验证损失上升至少 3%且成功数下降至少 3 局的组合，命中则换训练种子复核。再看 E2 是否至少两轮落后 E1 达 3 局，若满足且遮罩已核验则跑 E6、E7。其余情况用新种子重复。阈值用于安排算力，不代表显著性。",
        3,
    )
    put(
        "读数顺序",
        "下列损失按训练专家、训练在线、留出专家、同初态在线验证、不同初态在线验证排列，均为固定窗口的流匹配损失。梯度按专家内部、专家与在线、在线内部排列，每项为平均余弦和负值比例。不同配对会共享小批，不能把它们当成独立试验。E1 的在线数据仅作诊断，不参与训练。",
        4,
    )
    put(
        "匹配复查",
        "近物夹爪异号差为 15.25 个百分点。逐一排除在线训练初态后仍为 +9.67 至 +16.56 个百分点。E6 按训练池内单步动作分歧选高分位置，E7 在同轨、同阶段按曝光量匹配随机位置。两组各 174 个原动作，每轮各屏蔽 1,610/21,520 次直接监督，两组偶合 32 个动作。只在分歧分支被选中后才进行训练。",
        5,
    )
    # 前文已说明五项读数顺序
    for r in z["runs"]:
        for c in r["checks"]:
            n = c["step"]
            arm, seed, target, *retry = r["name"].split("_")
            tag = "共享起点" if not n else f"{arm} · 种子 {seed} · {n} 次"
            if retry:
                tag += " · " + retry[0]
            if "success" not in c:
                continue
            vals = "、".join(
                f"{c['loss'][x]:.5f}"
                for x in [
                    "train_demo",
                    "train_online",
                    "val_demo",
                    "val_seen_online",
                    "val_online",
                ]
            )
            body = f"整任务 {c['success']}/30，曾入屉 {c['inside']}/30，成功入屉者首次入屉中位步数 {c['med'] if c['med'] is not None else '无'}。五项损失依次为 {vals}。"
            if "grad" in c:
                body += (
                    "梯度余弦与负值比例依次为 "
                    + "、".join(
                        f"{c['grad'][k][0]:+.3f}（{c['grad'][k][1]:.1%}）"
                        for k in ["demo_demo", "demo_online", "online_online"]
                    )
                    + "。"
                )
                body += (
                    "跨来源分阶段余弦为 "
                    + "、".join(f"{k} {v:+.3f}" for k, v in c["phase"].items())
                    + "。"
                )
            put(tag, clock(c["time"]) + "，" + body, c["time"])
    for a in z["notices"]:
        k = (
            a["label"]
            .replace("decision", "首轮分析与决策")
            .replace("choice", "选组 ")
            .replace("round", "复核结果 ")
            .replace("tail", "截止前补测")
        )
        put(k, clock(a["time"]) + "，" + a["text"], a["time"])
    if z.get("watchdog"):
        put(
            "离线巡检安排",
            "12 月 17 日晚起，训练机每分钟巡检并留存结果。Mac 关机期间本页显示上次同步时间，恢复登录联网后补齐完整评估、决策和巡检异常。调度意外退出时，确认原进程、锁与三卡均空闲，复核已完成组后才限次重启。未完成组另存后重跑，不和原记录拼接。",
            1797511492,
        )
    return sorted(out, reverse=True)


def status(z):
    s = z["state"]
    done = "、".join(
        r["name"].split("_")[0] + "(" + r["name"].split("_")[1] + ")"
        for r in z["runs"]
        if r["done"]
    )
    r = next((r for r in z["runs"] if r["name"] == s.get("run")), None)
    lead = "实时进度｜" + clock(z["utc"]) + " 北京时间。"
    if z["expired"] or s["stage"] in ("预算收尾", "截止"):
        val = (
            "已到本轮停止时间，未完成的评估不计入结论。"
            if z["expired"] or s["stage"] == "截止"
            else "剩余预算不足以完成新一轮，已收尾。"
        )
    elif not z["alive"] or s["stage"] == "出错":
        val = "队列异常，等待复核。只报告已写入的完整评估。"
    elif s["stage"] == "训练与评估":
        val = s["arm"] + "，训练种子 " + str(s["seed"]) + "。"
        if not r or not r["checked"]:
            val += "正在加载模型与固定回放。"
        else:
            val += f"完成 {r['updates']}/{s['target']} 次更新。"
            if r["median"]:
                val += f"每次纯更新中位耗时 {r['median']} 秒。"
            if r["checks"] and "success" not in r["checks"][-1]:
                c = r["checks"][-1]
                val += f"正在评估第 {c['step']} 次的闭环表现。"
                if "grad" in c:
                    val += (
                        f"该点跨来源梯度余弦均值 {c['grad']['demo_online'][0]:+.3f}。"
                    )

            elif not r["updates"]:
                val += "正在核验初始策略。"
    else:
        val = s["stage"] + "。"
    monitor = z.get("watchdog", {})
    if monitor and monitor["action"] not in ("running", "final"):
        val += "服务器巡检记录为“" + monitor["text"] + "”。"
    if (
        monitor
        and monitor["action"] != "final"
        and z["utc"] - monitor["timestamp"] > 240
    ):
        val += "巡检记录已超过四分钟未更新。"
    selected = next((a for a in z["notices"] if a["label"] == "decision"), None)
    if selected:
        val += "首轮已分析，见下方首轮分析与决策。"
    return (
        lead
        + val
        + ("已完成 " + done + "。" if done else "")
        + "本轮算力截止为 12 月 18 日 12 时。"
    )


def match(doc, label):
    m = list(
        re.finditer(
            r'<p id="([^"]+)">(' + re.escape(label) + r"[^<]*)</p>", doc["content"]
        )
    )
    if len(m) != 1:
        raise ValueError("待更新段落已改变，请保留人工编辑")
    return m[0]


def validate_original(doc):
    m = match(doc, "实时进度｜")
    src = doc["content"]
    # 只有上次写入的纯文本进度段允许替换，人工修改后保留。
    previous = CACHE / "last.txt"
    pending = CACHE / "pending-progress.json"
    initial = "实时进度｜12 月 16 日夜间，已锁定训练与验证范围，正在生成固定回放清单。计划运行到 12 月 17 日中午 12 时，以下时间均为北京时间。"
    old = html.unescape(m.group(2))
    # 断电可能发生在正式提交与回读之间。只认上次已预览的精确文本及两侧上下文。
    if pending.exists():
        prior = json.loads(pending.read_text())
        if (
            old == prior["value"]
            and src[max(0, m.start() - 90) : m.start()] == prior["before"]
            and src[m.end() : m.end() + 100] == prior["after"]
        ):
            atomic_text(previous, old)
    if old != initial and (not previous.exists() or old != previous.read_text()):
        raise ValueError("实时进度段有外部修改，已停止替换")


def patch(doc, which, xml, checks):
    label = "实时进度｜" if which == "block_replace" else "本轮记录｜"
    m = match(doc, label)
    src = doc["content"]
    rev = str(doc["revision_id"])
    previous = CACHE / "last.txt"
    pending = CACHE / "pending-progress.json"
    if which == "block_replace":
        validate_original(doc)
    stamp = str(time.time_ns())
    (CACHE / (stamp + ".json")).write_text(
        json.dumps(
            dict(version=rev, context=src[max(0, m.start() - 240) : m.end() + 240]),
            ensure_ascii=False,
        )
    )
    args = (
        "docs",
        "+update",
        "--doc",
        DOC,
        "--command",
        which,
        "--block-id",
        m.group(1),
        "--revision-id",
        rev,
        "--doc-format",
        "xml",
        "--content",
        "-",
    )
    pre = lark(*args, "--dry-run", data=xml)
    assert pre["dry_run"] and pre["ok"]
    if which == "block_replace":
        atomic_text(
            pending,
            json.dumps(
                {
                    "value": checks[0],
                    "before": src[max(0, m.start() - 90) : m.start()],
                    "after": src[m.end() : m.end() + 100],
                },
                ensure_ascii=False,
            ),
        )
    try:
        lark(*args, data=xml)
    except Exception:
        pass
    now = read()
    updated = now["content"]
    assert all(updated.count(html.escape(x, quote=False)) == 1 for x in checks)
    # 只校验目标相邻内容，其他位置保留协作者增补。
    if which == "block_replace":
        cut = match(now, label)
        assert (
            src[max(0, m.start() - 90) : m.start()]
            == updated[max(0, cut.start() - 90) : cut.start()]
        )
        assert src[m.end() : m.end() + 100] == updated[cut.end() : cut.end() + 100]
        atomic_text(previous, html.unescape(cut.group(2)))
    else:
        assert m.group() in updated and src[m.end() : m.end() + 80] in updated
    print("飞书已核验", rev, now["revision_id"], len(checks), flush=True)
    return now


def sync(z, dry=False):
    guard()
    doc = read()
    if dry:
        print(status(z), [(tag, body[:28]) for _, tag, body in make_items(z)])
        return
    validate_original(doc)
    missing = [(k, t) for _, k, t in make_items(z) if k not in doc["content"]]
    # 离线一夜后可能有几十项。每批都重新取修订号，较新结果始终排在前面。
    while missing:
        batch = missing[-12:]
        missing = missing[:-12]
        xml = "".join(
            "<p><b>" + html.escape(k) + "</b>" + html.escape(v) + "</p>"
            for k, v in batch
        )
        doc = patch(doc, "block_insert_after", xml, [k for k, v in batch])
    value = status(z)
    if value not in doc["content"]:
        patch(doc, "block_replace", "<p>" + html.escape(value) + "</p>", [value])


def once(dry=False):
    with (CACHE / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        z = fetch()
        atomic_text(CACHE / "snapshot.json", json.dumps(z, ensure_ascii=False))
        print(status(z), flush=True)
        sync(z, dry)
        return z["expired"] or z["state"]["stage"] in ("预算收尾", "截止")


if __name__ == "__main__":
    os.umask(0o077)
    if "--watch" in sys.argv:
        with (CACHE / "watch.lock").open("a") as guardfile:
            fcntl.flock(guardfile, fcntl.LOCK_EX | fcntl.LOCK_NB)
            while time.time() < STOP:
                try:
                    if once():
                        break
                except Exception as e:
                    print(
                        clock(time.time()),
                        type(e).__name__,
                        str(e)[:65]
                        if isinstance(e, (RuntimeError, ValueError))
                        else "同步待复查",
                        flush=True,
                    )
                time.sleep(180)
    else:
        once("--preview" in sys.argv)
