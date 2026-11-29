"""从有直接证据的教师中断恢复，保留原尝试与独立费用账本。"""
import argparse
import errno
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
import uuid


def read(path):
    return json.loads(path.read_bytes())


def digest(value):
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        json.dump(data, f, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def marker(run, attempt):
    if not re.fullmatch("[0-9a-f]{32}", attempt):
        raise ValueError("无效的教师尝试编号")
    p = run / "teacher" / "pre-submit" / (attempt + ".json")
    if not p.exists():
        return False
    m = read(p)
    if (m["attempt"] != attempt or m["reason"] != "heartbeat_unavailable_before_queue"
            or m["submitted"] is not False):
        raise ValueError("恢复回执无法证明请求尚未进入队列")
    return True


def committed(run):
    checkpoints = run / "checkpoints"
    numeric = sorted((p for p in checkpoints.glob("[0-9]*") if p.is_dir() and p.name.isdecimal()),
                     key=lambda p: int(p.name))
    if not numeric:
        return False
    last = numeric[-1]
    host = run / f"host-{last.name}.json"
    if not ((last / "_CHECKPOINT_METADATA").is_file() and (last / "params").is_dir()
            and (last / "agent").is_dir() and host.is_file() and read(host)["step"] == int(last.name)):
        raise ValueError("最近模型与主机检查点不完整，不能自动恢复")
    state = read(host)
    if "replay_steps" in state:
        # 主机回执先于 Orbax 提交。须验证两个张量树和该 host 实际会恢复的准入样本前缀。
        meta = read(last / "_CHECKPOINT_METADATA")
        if (type(meta.get("commit_timestamp_nsecs")) is not int or meta["commit_timestamp_nsecs"] <= 0
                or set(meta.get("item_handlers", {})) != {"agent", "params"}
                or any(not (last / group / name).is_file() or not (last / group / name).stat().st_size
                       for group in ("agent", "params") for name in ("_METADATA", "manifest.ocdbt"))):
            raise ValueError("Orbax 张量树缺少已提交的数据清单")
        count = state["replay_steps"]
        if type(count) is not int or not 0 <= count <= state["step"]:
            raise ValueError("主机检查点的准入步数无效")
        buffers = checkpoints / "buffers"
        for index in range(1, count + 1):
            item = buffers / f"{index:012d}.pkl"
            if not item.is_file() or not item.stat().st_size:
                raise ValueError(f"已准入的回放前缀不完整 {index}")
    return True


def preserve(run, history, attempt, *, settled=None):
    archive = history / attempt / "original-run"
    evidence = history / attempt / "billing-interruption.json"
    def verified(source):
        return (marker(source, attempt) if settled is None else
                evidence.is_file() and read(evidence)["request_digest"] == settled
                and fee_status(history.parent.parent, source, read(evidence)) == "settled")
    if not archive.is_dir():
        if not verified(run):
            raise ValueError("缺少本次尝试的断线或核账证据")
        committed(run)
        archive.parent.mkdir(parents=True, exist_ok=True)
        run.rename(archive)
    if not verified(archive):
        raise ValueError("先前尝试的断线证据不完整")
    if not committed(archive):
        if run.exists():
            raise ValueError("干净重启的目的地已有训练数据")
        return False
    if run.is_dir():
        # 重启发生在激活副本后、开始新尝试前。
        if not (run / "recovered-from.json").is_file() or read(run / "recovered-from.json") != attempt:
            raise ValueError("恢复目的地与已保留的尝试不一致")
        return True

    def copy_file(src, dst):
        rel = Path(src).relative_to(archive)
        # Orbax 的已提交张量、按步原子替换的 pkl 与已封存轨迹的二进制数组均不可原地修改。
        if (len(rel.parts) > 2 and rel.parts[0] == "checkpoints"
                and (rel.parts[1].isdecimal() or rel.parts[1] == "buffers" and rel.suffix == ".pkl")
                or rel.parts[0] == "trajectories" and rel.suffix == ".bin"):
            try:
                return os.link(src, dst)
            except OSError as err:
                if err.errno not in (errno.EXDEV, errno.EOPNOTSUPP, errno.EPERM):
                    raise
        return shutil.copy2(src, dst)

    with tempfile.TemporaryDirectory(dir=history) as scratch:
        restored = Path(scratch) / "run"
        shutil.copytree(archive, restored, copy_function=copy_file, symlinks=True)
        write(restored / "recovered-from.json", attempt)
        restored.rename(run)
    return True


def fee_status(root, run, evidence):
    """将某次失败的菜单、步数、上下文及两张图片逐一关联到真实队列请求。"""
    queue = root / "teacher-queue"
    identity = evidence["request_digest"]
    receipt_id = evidence["decision_receipt"]
    if not all(re.fullmatch("[0-9a-f]{64}", s) for s in (identity, receipt_id)):
        raise ValueError("教师请求或选令回执摘要无效")
    receipt_file = run / "teacher" / "decisions" / (receipt_id + ".json")
    receipt = read(receipt_file)
    if (receipt["failure"] != "BudgetError" or receipt["local_only"] is not False
            or receipt["api"] != "/v1/decisions" or receipt["model"] != "gpt-6-luna"
            or receipt["reference_protocol"] != "initial_fixed_camera_target_v1"
            or digest([receipt[k] for k in ("api", "model", "episode", "step", "menu_version",
                                            "reference_protocol")]) != receipt_id):
        return None
    if read(queue / "responses" / (identity + ".json")) != {"id": identity, "error": "unreconciled"}:
        return None
    with gzip.open(queue / "requests" / (identity + ".json.gz"), "rb") as stream:
        data = stream.read(96 * 1024**2 + 1)
    if len(data) > 96 * 1024**2:
        raise ValueError("教师请求过大")
    payload = json.loads(data)["payload"]
    parts = payload["content"]
    if (digest(payload) != identity or payload["operation"] != "decision" or payload.get("api") != receipt["api"]
            or payload.get("model") != receipt["model"] or digest(payload["schema"]) != receipt["menu_version"]
            or [part["type"] for part in parts] != ["input_text", "input_image", "input_image"]):
        return None
    context = json.loads(parts[0]["text"])
    if (context["step"] != receipt["step"] or context["main"] != payload["schema"]["MAIN"]
            or digest([context, *(hashlib.sha256(p["image_url"].encode("ascii")).hexdigest()
                                  for p in parts[1:])]) != receipt["input_hash"]):
        return None
    archived = queue / "accounted-at-bound" / (identity + ".json")
    if archived.is_file():
        mark = read(archived)
        status = "settled"
    elif (queue / "paused.json").is_file():
        mark = read(queue / "paused.json")
        status = "awaiting_settlement"
    else:
        return None
    if (set(mark) == {"cause_id", "error", "time"} and mark["cause_id"] == identity
            and mark["error"] == "unreconciled" and type(mark["time"]) in (int, float)
            and math.isfinite(mark["time"]) and -2 <= receipt_file.stat().st_mtime - mark["time"] <= 30):
        return status
    return None


def identify_failure(root, run, history, old):
    """只认可该训练进程的决策费用异常；原始退出回执及旧训练日志保持原样。"""
    attempt_dir = history / old["attempt"]
    saved = attempt_dir / "billing-interruption.json"
    if saved.exists():
        evidence = read(saved)
        if evidence["attempt"] != old["attempt"] or not fee_status(root, run, evidence):
            raise ValueError("保存的训练失败证据与队列不一致")
        return evidence
    if old.get("exit_code") != 1:
        return None
    result = attempt_dir / "result.json"
    end = old.get("ended_ns") or result.stat().st_mtime_ns
    start = max(old.get("started_ns", 0), end - 180 * 10**9)
    log = root / "logs" / old.get("log_file", "both.log")
    if not log.is_file():
        return None
    with log.open("rb") as stream:
        stream.seek(max(old.get("log_offset", 0), log.stat().st_size - 16384, 0))
        tail = stream.read().decode(errors="replace").rsplit("Traceback (most recent call last):", 1)[-1]
    fatal = "RuntimeError: V2 在线教师未返回有效选令：BudgetError"
    if fatal not in tail.splitlines():
        return None
    receipts = [p for p in (run / "teacher" / "decisions").glob("*.json")
                if start <= p.stat().st_mtime_ns <= end and read(p).get("failure") == "BudgetError"]
    queue = root / "teacher-queue"
    ids = {p.stem for p in (queue / "accounted-at-bound").glob("*.json")
           if re.fullmatch("[0-9a-f]{64}", p.stem)}
    paused = queue / "paused.json"
    if paused.is_file() and read(paused).get("error") == "unreconciled":
        # 当前原始暂停是最近的实际故障，不能把它错配到同一输入的旧占款。
        ids = {read(paused)["cause_id"]}
    ids.discard(old.get("retry_digest"))
    matches = []
    for row in receipts:
        for identifier in ids:
            evidence = dict(attempt=old["attempt"], decision_receipt=row.stem, request_digest=identifier)
            if fee_status(root, run, evidence):
                matches.append(evidence)
    if len(matches) != 1:
        return None
    write(saved, matches[0])
    return matches[0]


def relay_healthy(root):
    queue = root / "teacher-queue"
    if (queue / "stop").exists() or (queue / "paused.json").exists():
        raise RuntimeError("队列停止或费用暂停，禁止自动重试")
    path = queue / "heartbeat.json"
    if not path.exists():
        return False
    h = read(path)
    b = h["budget"]
    if (h["model"] != "gpt-6.2-astra"
            or h["decision_backend"] != {"api": "/v1/decisions", "model": "gpt-6-luna"}
            or b["ledger_id"] != (root / "ledger.sha256").read_text().strip()
            or b["limit_microusd"] != 10_000_000 or b["blocked"]
            or b["reserved_microusd"] or b["remaining_microusd"] <= 210_000):
        raise RuntimeError("账本、余额或教师后端未通过核验，禁止自动重试")
    age = time.time() - h["time"]
    if age < 0:
        raise RuntimeError("教师心跳时间位于未来，禁止自动重试")
    return age < 60


def wait_for_healthy_relay(root):
    while not relay_healthy(root):
        time.sleep(5)


def supervise(root, arm, command):
    if arm != "both":
        return subprocess.run(command).returncode
    run = root / "runs" / arm
    history = root / "recovery" / arm
    current = history / "current.json"
    retries = 0
    retry_digest = None
    while True:
        if current.exists():
            old = read(current)
            if not re.fullmatch("[0-9a-f]{32}", old["attempt"]):
                raise ValueError("无效的训练尝试编号")
            archive = history / old["attempt"] / "original-run"
            source = archive if archive.is_dir() else run
            interrupted = (old["state"] in {"training", "disconnected"}
                           and (marker(run, old["attempt"]) or marker(archive, old["attempt"])))
            evidence = None
            if old["state"] in {"failed", "awaiting_settlement"}:
                evidence = identify_failure(root, source, history, old)
                if evidence is None:
                    raise RuntimeError("前次失败缺少可核对的教师断线或费用证据")
                status = fee_status(root, source, evidence)
                if status == "awaiting_settlement":
                    write(current, {**old, "state": "awaiting_settlement", **evidence})
                    print("本次在线选令费用待核，已释放训练资源。", flush=True)
                    return 75
                if status != "settled":
                    raise ValueError("远端费用归档不完整")
                # 核账工具先归档暂停，再由本机中继发布新的无预留心跳。
                queue = root / "teacher-queue"
                h = queue / "heartbeat.json"
                if (not h.is_file() or read(h).get("budget", {}).get("reserved_microusd")
                        or (queue / "paused.json").is_file() or not relay_healthy(root)):
                    write(current, {**old, "state": "awaiting_settlement", **evidence})
                    return 75
                retry_digest = evidence["request_digest"]
            if interrupted or evidence:
                if retries >= 3:
                    raise RuntimeError("三次恢复仍反复断线，原始失败记录已保留")
                if interrupted:
                    wait_for_healthy_relay(root)
                    retry_digest = old.get("retry_digest")
                resume = preserve(run, history, old["attempt"], settled=evidence and retry_digest)
                if not resume:
                    command = [part for part in command if part != "--resume"]
                if resume and "--resume" not in command:
                    command = [*command, "--resume"]
                retries += 1
            elif old["state"] != "complete":
                raise RuntimeError("前次尝试的结束原因未知，禁止覆盖")
        attempt = uuid.uuid4().hex
        record = {"attempt": attempt, "state": "training", "started_ns": time.time_ns()}
        stderr = Path("/proc/self/fd/2")
        if stderr.exists():
            target = stderr.resolve()
            if target.is_file() and target.parent == root / "logs":
                record.update(log_file=target.name, log_offset=target.stat().st_size)
        env = {**os.environ, "RSI_PRE_SUBMIT_ATTEMPT": attempt}
        env.pop("RSI_RETRY_ACCOUNTED_DECISION", None)
        if retry_digest:
            env["RSI_RETRY_ACCOUNTED_DECISION"] = retry_digest
            record["retry_digest"] = retry_digest
        write(current, record)
        code = subprocess.run(command, env=env).returncode
        state = "complete" if code == 0 else "disconnected" if marker(run, attempt) else "failed"
        record.update(state=state, exit_code=code, ended_ns=time.time_ns())
        write(history / attempt / "result.json", record)
        write(current, record)
        if state == "failed" and identify_failure(root, run, history, record):
            continue
        if state != "disconnected":
            return code
        print("教师提交前断线，等待原中继与同一账本恢复。原尝试将完整封存。", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("arm", choices=["baseline", "both"])
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    raise SystemExit(supervise(args.root, args.arm, args.command))
