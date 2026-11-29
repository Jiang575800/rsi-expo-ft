"""为指定实验的 GPU 队列转交本地教师请求与回执。"""
import argparse
import base64
import concurrent.futures
import fcntl
import getpass
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from expo_ft.subtasks import Teacher
from expo_ft.subtasks import relay
from expo_ft.subtasks._storage import write_json
from expo_ft.subtasks.budget import Budget, BudgetError


OFFICIAL = "https://api.openai.com/v1/responses"
# Trisol 每次 exec 的 stdout 限制为 256 KiB，base64 后仍须低于此值。
CHUNK = 144 * 1024
KEYS = {"OPENAI_API_KEY", "RSI_TEACHER_API_KEY"}
DIALOG = '''
activate
set answer to display dialog "请输入已有 OpenAI API 密钥。教师请求使用实验共享账本中的剩余额度。" default answer "" with hidden answer with title "RSI 教师实验" buttons {"取消", "启用"} default button "启用" cancel button "取消" with icon note
return text returned of answer
'''


def get_key(source):
    if source == "env":
        key = os.environ.get("OPENAI_API_KEY", "") or os.environ.get("RSI_TEACHER_API_KEY", "")
    elif source == "dialog":
        dialog = subprocess.run(["/usr/bin/osascript", "-e", DIALOG], capture_output=True, text=True,
                                env=child_environment())
        key = dialog.stdout if dialog.returncode == 0 else ""
    else:
        if not sys.stdin.isatty():
            raise RuntimeError("终端模式需要交互式 TTY")
        key = getpass.getpass("OpenAI API 密钥（隐藏输入） ")
    for name in KEYS:
        os.environ.pop(name, None)
    key = key.strip()
    if not re.fullmatch(r"sk-[A-Za-z0-9._-]{16,}", key):
        raise RuntimeError("本机未收到有效格式的 API 凭证")
    return key


def child_environment():
    return {k: v for k, v in os.environ.items() if k not in KEYS}


def remote(code, *args):
    job = os.environ["RSI_TRISOL_JOB"]
    team = os.environ["RSI_TRISOL_TEAM"]
    proc = subprocess.run(["bohr", "trisol", "train", "exec", job, "--team", team, "--no-input",
                           "--", "python3", "-c", code, *map(str, args)],
                          capture_output=True, text=True, timeout=50, env=child_environment())
    lines = proc.stdout.rstrip().splitlines()
    if proc.returncode or not lines or lines[-1] != "exit_code: 0":
        raise ConnectionError("Trisol 队列连接失败")
    return "\n".join(lines[:-1]).strip()


def budget_heartbeat(budget):
    status = budget.status()
    with budget.path.open("rb") as journal:
        ledger_id = hashlib.sha256(journal.readline()).hexdigest()
    return {k: status[k] for k in ("limit_microusd", "remaining_microusd", "reserved_microusd", "blocked")} | {
        "ledger_id": ledger_id,
    }


def pending(budget=None):
    return json.loads(remote('''
import json, os, re, sys, time
from pathlib import Path
q = Path(sys.argv[1])
q.mkdir(parents=True, exist_ok=True)
if (q/"stop").exists():
 print("null")
else:
 h = q/"heartbeat.json"; t = q/"heartbeat.tmp"
 t.write_text(json.dumps({"time":time.time(), "model":sys.argv[2], "budget":json.loads(sys.argv[3]),
                          "decision_backend":json.loads(sys.argv[4])})); os.replace(t,h)
 paths = [(p.stat().st_mtime,p.name[:-8],p.stat().st_size) for p in (q/"requests").glob("*.json.gz")
          if re.fullmatch("[0-9a-f]{64}",p.name[:-8]) and not (q/"responses"/(p.name[:-8]+".json")).exists()]
 print(json.dumps(sorted(paths)[:32]))
''', relay.queue_directory(), relay.configured_model(), json.dumps(budget), json.dumps(relay.DECISION_BACKEND)))


def pull(identity, size):
    if not re.fullmatch(r"[0-9a-f]{64}", identity) or not 0 < size <= relay.MAX_BYTES + 64 * 1024:
        raise ValueError("无效的远端请求文件")

    def read(offset):
        text = remote('''
from pathlib import Path
import sys,base64
with Path(sys.argv[1]).open("rb") as f:
 f.seek(int(sys.argv[2]));print(base64.b64encode(f.read(int(sys.argv[3]))).decode())
''', relay.queue_directory() / "requests" / (identity + ".json.gz"), offset, CHUNK)
        raw = base64.b64decode(text, validate=True)
        if len(raw) != min(CHUNK, size - offset):
            raise ConnectionError("远端分块读取不完整")
        return raw

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as workers:
        blob = b"".join(workers.map(read, range(0, size, CHUNK)))
    return relay.decode_envelope(blob)


def push(identity, receipt):
    if not re.fullmatch(r"[0-9a-f]{64}", identity) or receipt["id"] != identity:
        raise ValueError("无法发布请求编号不匹配的回执")
    raw = json.dumps(receipt, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    sha = hashlib.sha256(raw).hexdigest()
    target = relay.queue_directory() / "responses" / (identity + ".json")
    # 回执通常只需一次 exec。分块限制同时避免平台命令行长度限制。
    for offset in range(0, len(raw), 8192):
        part = raw[offset:offset+8192]
        remote('''
from pathlib import Path
import base64, hashlib, os, sys
p=Path(sys.argv[1]); offset=int(sys.argv[2]); data=base64.b64decode(sys.argv[3],validate=True)
size=int(sys.argv[4]); sha=sys.argv[5]
p.parent.mkdir(parents=True,exist_ok=True)
if p.exists():
 if hashlib.sha256(p.read_bytes()).hexdigest()!=sha: raise ValueError("conflict")
else:
 t=p.with_name(p.name+"."+sha+".part")
 with t.open("wb" if offset==0 else "r+b") as f:
  f.seek(offset);f.write(data);f.flush();os.fsync(f.fileno())
 if offset+len(data)==size:
  if hashlib.sha256(t.read_bytes()).hexdigest()!=sha: raise ValueError("digest")
  os.replace(t,p)
''', target, offset, base64.b64encode(part).decode(), len(raw), sha)


def stream_requests(queue, receipts, teacher):
    from scripts.libero_pro.queue_stream import open_stream

    job = os.environ["RSI_TRISOL_JOB"]
    team = os.environ["RSI_TRISOL_TEAM"]
    command = ["bohr", "trisol", "train", "exec", job, "--team", team, "--no-input", "-i", "--"]
    with open_stream(command, queue, child_environment()) as stream:
        while True:
            work = stream.next({"budget": budget_heartbeat(teacher.budget), "model": relay.configured_model(),
                                "decision_backend": relay.DECISION_BACKEND})
            if work is None:
                return
            if work:
                identity, blob = work
                try:
                    receipt = relay.process_one(identity, relay.decode_envelope(blob), receipts,
                                                teacher.request_api, teacher.budget)
                except (ValueError, TypeError, KeyError, EOFError, gzip.BadGzipFile):
                    receipt = {"id": identity, "error": "invalid"}
                stream.publish(receipt)


def serve(journal, key, *, transport="poll"):
    raw_budget = os.environ.get("RSI_TEACHER_BUDGET", "")
    if not raw_budget or not Path(raw_budget).is_absolute():
        raise BudgetError("本机必须指定本轮已初始化的绝对账本路径")
    if os.environ.get("RSI_TEACHER_QUEUE"):
        raise ValueError("本机发送端不能同时启用 GPU 请求模式")
    model = relay.configured_model()
    teacher = Teacher(journal, model=model, endpoint=OFFICIAL, api_key=key)
    if not isinstance(teacher.budget, Budget) or teacher.budget.path != Path(raw_budget).resolve():
        raise BudgetError("本机教师未连接本轮费用账本")
    receipts = teacher.budget.path.with_name(teacher.budget.path.name + ".requests")
    receipts.mkdir(mode=0o700, exist_ok=True)
    journal.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (receipts / ".broker.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        write_json(journal / "ready.json", {"pid": os.getpid(), "model": model, "queue": str(relay.queue_directory()),
                                            "budget": str(teacher.budget.path), "time": time.time(),
                                            "decision_backend": relay.DECISION_BACKEND})
        print("本机教师已连接本轮费用账本，等待实验队列。", flush=True)
        while True:
            try:
                if transport == "stream":
                    return stream_requests(relay.queue_directory(), receipts, teacher)
                work = pending(budget_heartbeat(teacher.budget))
                if work is None:
                    return
                for _, identity, size in work:
                    try:
                        envelope = pull(identity, size)
                        receipt = relay.process_one(identity, envelope, receipts, teacher.request_api, teacher.budget)
                    except (ValueError, TypeError, KeyError, EOFError, gzip.BadGzipFile):
                        receipt = {"id": identity, "error": "invalid"}
                    push(identity, receipt)
                if not work:
                    time.sleep(3)
            except (OSError, ValueError, subprocess.SubprocessError, BudgetError) as error:
                print("队列暂未完成，保留现有请求。", type(error).__name__, flush=True)
                time.sleep(5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key-source", choices=("env", "dialog", "terminal"), required=True)
    parser.add_argument("--journal", type=Path, required=True)
    parser.add_argument("--transport", choices=("poll", "stream"), default="poll")
    args = parser.parse_args()
    os.umask(0o077)
    serve(args.journal.resolve(), get_key(args.key_source), transport=args.transport)


if __name__ == "__main__":
    main()
