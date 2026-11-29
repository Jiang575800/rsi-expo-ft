"""原四卡实验完成后，根据两组实际准入的在线数据量配对扩采。"""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

import campaign


ROOT = campaign.ROOT
ARMS = ("baseline", "both")
STAGES = (80000, 160000, 240000)
MIN_STEPS = 20000
MIN_EPISODES = 100


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
        temp = Path(output.name)
        try:
            output.write(json.dumps(data, ensure_ascii=False, indent=2).encode() + b"\n")
            output.flush()
            os.fsync(output.fileno())
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    os.replace(temp, path)


def progress(phase, **fields):
    write(ROOT / "extension-status.json", dict(phase=phase, time=time.time(), **fields))
    print(phase, fields, flush=True)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checkpoint(run, step):
    saved = run / "checkpoints" / str(step)
    require((saved / "_CHECKPOINT_METADATA").is_file()
            and all((saved / name).is_dir() for name in ("agent", "params")), f"Orbax 检查点不完整 {saved}")
    host = read(run / f"host-{step}.json")
    count = host["replay_steps"]
    require(host["step"] == step and type(count) is int and 0 <= count <= step, "主机与模型的恢复步数不符")
    # 当前训练入口会按此连续前缀重放并重建成功标记。更高编号的中断尾部不参与恢复。
    files = {p.name for p in (saved.parent / "buffers").glob("*.pkl") if p.stat().st_size}
    require(all(f"{idx:012d}.pkl" in files for idx in range(1, count + 1)), "已准入的回放前缀不完整")
    return host


def measure(summary, host, evaluation, log):
    stage = summary["step"]
    replay_steps = env_steps = updates = 0
    accepted = []
    rows = [json.loads(line) for line in log.splitlines()]
    for row in rows:
        size = row["steps"]
        require(type(size) is int and size > 0 and row["step"] == env_steps + size, "逐局控制步不连续")
        env_steps += size
        guard = row["semantic"]
        require(guard["guard"] == "libero90_left_bowl_v2" and type(guard["accepted"]) is bool, "逐局语义回执无效")
        if guard["accepted"]:
            require(row["complete"] is True and guard["reasons"] == {}
                    and row["replay_range_inclusive"] == [replay_steps + 1, replay_steps + size], "准入回合与回放区间不符")
            accepted.append(row["episode"])
            replay_steps += size
        else:
            require(guard["reasons"] and row["replay_range_inclusive"] is None
                    and row["updates"] == updates, "隔离回合触发了训练更新或回放写入")
        require(row["replay_steps"] == replay_steps and row["updates"] >= updates, "回放步数或参数更新回退")
        updates = row["updates"]
    require(env_steps == stage == host["step"] and replay_steps == summary["replay_steps"] == host["replay_steps"]
            and len(rows) == summary["episode"] == host["episode"] and host["completed"] == [accepted]
            and updates == summary["updates"] == host["updates"], "逐局记录与训练摘要或主机检查点不符")
    scores = evaluation["tasks"][campaign.TASK]
    trials = scores["trials"]
    require(evaluation["sft_only"] is False and evaluation["split"] == "test" and evaluation["teacher_calls"] == 0
            and len(trials) == scores["episodes"] == len(campaign.PAIRS)
            and {(r["eval_seed"], r["init_id"]) for r in trials} == campaign.PAIRS
            and all(type(r["success"]) is bool for r in trials)
            and sum(r["success"] for r in trials) == scores["successes"], "配对的 90 局无教师终测不完整")
    return dict(step=stage, accepted_steps=replay_steps, accepted_episodes=len(accepted), updates=updates,
                eval_successes=scores["successes"], eval_episodes=len(trials),
                enough=replay_steps >= MIN_STEPS and len(accepted) >= MIN_EPISODES)


def milestone(stage, arm):
    return ROOT / "milestones" / str(stage) / arm


def verify_snapshot(directory):
    receipt = read(directory / "receipt.json")
    for name, expected in receipt["sha256"].items():
        require(sha((directory / name).read_bytes()) == expected, f"里程碑原始文件校验失败 {directory / name}")
    return receipt["counts"]


def snapshot(stage, arm):
    directory = milestone(stage, arm)
    if directory.exists():
        return verify_snapshot(directory)
    run = ROOT / "runs" / arm
    host = checkpoint(run, stage)
    files = ["training-summary.json", "evaluation.json", f"host-{stage}.json", "episodes.jsonl"]
    blobs = {name: (run / name).read_bytes() for name in files}
    summary = json.loads(blobs["training-summary.json"])
    require(summary["step"] == stage and json.loads(blobs[files[2]]) == host, "拒绝归档其他阶段或进行中的输出")
    counts = measure(summary, host, json.loads(blobs["evaluation.json"]), blobs["episodes.jsonl"])
    if arm == "both":
        campaign.verify_guidance(summary)
        counts["used_aux_windows"] = summary["used_aux_windows"]
        counts["first_aux_update"] = summary.get("first_aux_update")
        counts["enough"] = counts["enough"] and counts["used_aux_windows"] > 0
    previous = STAGES.index(stage) - 1
    if previous >= 0:
        old = milestone(STAGES[previous], arm)
        verify_snapshot(old)
        require(blobs["episodes.jsonl"].startswith((old / "episodes.jsonl").read_bytes()), "扩采未继承前一阶段逐局记录")
        require(summary["settings"] == read(old / "training-summary.json")["settings"], "扩采变更了训练设置")
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory.parent, prefix=".snapshot-") as tmp:
        stage_dir = Path(tmp) / "complete"
        stage_dir.mkdir()
        for name, data in blobs.items():
            (stage_dir / name).write_bytes(data)
        write(stage_dir / "receipt.json", {
            "arm": arm, "counts": counts, "sha256": {k: sha(v) for k, v in blobs.items()},
            "checkpoint": f"runs/{arm}/checkpoints/{stage}",
            "required": {"accepted_steps": MIN_STEPS, "accepted_episodes": MIN_EPISODES},
        })
        os.rename(stage_dir, directory)
    return counts


def wait_relay():
    queue = ROOT / "teacher-queue"
    while not campaign.relay_ready():
        if (queue / "paused.json").exists() or (queue / "stop").exists():
            raise RuntimeError("教师队列暂停，配对扩采停在最近已核验里程碑")
        if (queue / "heartbeat.json").exists():
            h = read(queue / "heartbeat.json")
            if 0 <= time.time() - h["time"] < 60:
                budget = h["budget"]
                if budget["blocked"] or budget["remaining_microusd"] <= 210000:
                    raise RuntimeError("原教师账本待核账或不足以预留一次选令，已停止扩采")
                require(budget["limit_microusd"] == 10000000
                        and budget["ledger_id"] == (ROOT / "ledger.sha256").read_text().strip(),
                        "教师账本或 10 美元额度不匹配")
        time.sleep(30)


def resume(arm, previous, target, lock_fds):
    run = ROOT / "runs" / arm
    if milestone(target, arm).exists() or read(run / "training-summary.json")["step"] == target:
        return snapshot(target, arm)
    verify_snapshot(milestone(previous, arm))
    summary = read(run / "training-summary.json")
    require(summary["step"] == previous, "当前训练摘要与已封存里程碑不匹配")
    latest = max(int(p.name) for p in (run / "checkpoints").iterdir() if p.is_dir() and p.name.isdecimal())
    require(previous <= latest <= target, "最近模型检查点不属于该阶段")
    checkpoint(run, latest)
    if arm == "both":
        wait_relay()
    progress("配对扩采", arm=arm, previous=previous, resume_checkpoint=latest, target=target)
    args = ["python3", campaign.LEASE, "run", "--", "bash", str(ROOT / "train.sh"), arm,
            "--resume", f"--max_steps={target}", "--keep_period=80000"]
    with (ROOT / "logs" / f"extend-{target}-{arm}.log").open("ab", buffering=0) as log:
        subprocess.run(args, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                       check=True, pass_fds=lock_fds)
    return snapshot(target, arm)


def expand(lock_fds):
    # 原 campaign 已完成并释放互斥锁。每段保留其所使用的封存入口。
    for name, expected in read(ROOT / "code.sha256.json").items():
        require(sha((ROOT / name).read_bytes()) == expected, f"正式实验代码发生变化 {name}")
    stage = STAGES[0]
    counts = {arm: snapshot(stage, arm) for arm in ARMS}
    while not all(r["enough"] for r in counts.values()) and stage != STAGES[-1]:
        target = STAGES[STAGES.index(stage) + 1]
        progress("等待配对扩采", previous=stage, target=target, counts=counts)
        if not milestone(target, "both").exists() and read(ROOT / "runs" / "both" / "training-summary.json")["step"] < target:
            wait_relay()
        counts = {arm: resume(arm, stage, target, lock_fds) for arm in ARMS}
        stage = target
    achieved = all(r["enough"] for r in counts.values())
    phase = "达到两项数据量目标" if achieved else "已到扩采上限，仍有未达标项"
    stop = ROOT / "teacher-queue" / "stop"
    if not stop.exists():
        write(stop, dict(reason=phase, paired_step=stage))
    progress(phase, stage=stage, counts=counts)
    return counts


def main():
    with (ROOT / "extension.lock").open("a") as extension:
        fcntl.flock(extension, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            progress("等待原四卡实验完成")
            observed = None
            while True:
                path = ROOT / "status.json"
                if path.exists():
                    phase = read(path)["phase"]
                    if phase == "全部完成":
                        break
                    if phase != observed:
                        if phase == "中断":
                            progress("原实验中断，等待其恢复并完成")
                        observed = phase
                time.sleep(30)
            with (ROOT / "campaign.lock").open("a") as original:
                fcntl.flock(original, fcntl.LOCK_EX)
                require(read(ROOT / "status.json")["phase"] == "全部完成", "原四卡实验尚未完成")
                return expand((extension.fileno(), original.fileno()))
        except Exception as exc:
            sealed = {}
            for stage in STAGES:
                for arm in ARMS:
                    directory = milestone(stage, arm)
                    if directory.exists():
                        try:
                            result = verify_snapshot(directory)
                        except (OSError, ValueError, KeyError) as error:
                            result = {"error": str(error)}
                        sealed.setdefault(str(stage), {})[arm] = result
            progress("扩采中断", detail=str(exc), sealed=sealed)
            raise


if __name__ == "__main__":
    main()
