"""在已分配的四卡作业上，依次运行纯 SFT 对照、双关组和在线教师组。"""
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import time

ROOT = Path("/trisol/output/rsi-black-bowl-v2-1129")
LEASE = "/trisol/output/gpu-guard/自动恢复.py"
TASK = "libero90_task_60"
SEEDS = (142, 242, 342)
PAIRS = {(seed, layout) for seed in SEEDS for layout in range(20, 50)}


def read(path):
    return json.loads(path.read_bytes())


def status(phase, **details):
    target = ROOT / "status.json"
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(phase=phase, time=time.time(), **details), ensure_ascii=False) + "\n")
    tmp.replace(target)
    print(phase, details, flush=True)


def sft_results():
    rows = []
    for seed, layout in sorted(PAIRS):
        path = ROOT / "sft" / str(seed) / TASK / f"init-{layout:03}.json"
        if not path.exists():
            return None
        item = read(path)
        if (item["protocol"]["seed"] != seed or item["trial"]["init_id"] != layout
                or item["protocol"]["sft_only"] is not True or item["teacher_calls"] != 0):
            raise ValueError(f"SFT 回执与配对计划不符 {path}")
        rows.append(dict(item["trial"], eval_seed=seed))
    return rows


def relay_ready():
    queue = ROOT / "teacher-queue"
    path = queue / "heartbeat.json"
    if not path.exists() or (queue / "paused.json").exists() or (queue / "stop").exists():
        return False
    h = read(path)
    b = h["budget"]
    return (0 <= time.time() - h["time"] < 60 and h["model"] == "gpt-6.2-astra"
            and h.get("decision_backend") == {"api": "/v1/decisions", "model": "gpt-6-luna"}
            and b["ledger_id"] == (ROOT / "ledger.sha256").read_text().strip()
            and b["limit_microusd"] == 10_000_000 and b["remaining_microusd"] > 210_000 and not b["blocked"])


def verify_guidance(summary):
    if summary["decisions"]["total"] <= 0:
        raise ValueError("双开组缺少在线选令")
    if summary["used_aux_windows"] == 0:
        labels = summary["labels"][TASK]
        if labels["pending"] or labels["reviewed_episodes"] != (labels["candidate_episodes"] + 3) // 4:
            raise ValueError("双开组视觉复核回执不完整")
        print("本阶段实际使用的辅助窗口为零", labels, flush=True)


def run_arm(arm):
    run = ROOT / "runs" / arm
    summary = run / "training-summary.json"
    if not summary.exists():
        checkpoint = run / "checkpoints"
        committed = [p for p in checkpoint.glob("[0-9]*") if p.is_dir() and p.name.isdecimal()
                     and (run / f"host-{p.name}.json").exists()]
        args = ["python3", LEASE, "run", "--", "bash", str(ROOT / "train.sh"), arm]
        if committed:
            args.append("--resume")
        with (ROOT / "logs" / f"{arm}.log").open("ab", buffering=0) as log:
            status("训练", arm=arm)
            subprocess.run(args, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, check=True)
    final = read(summary)
    evaluation = read(run / "evaluation.json")
    rows = evaluation["tasks"][TASK]["trials"]
    if (final["step"] != 80000 or final["updates"] <= 0 or evaluation["teacher_calls"] != 0
            or {(r["eval_seed"], r["init_id"]) for r in rows} != PAIRS or len(rows) != len(PAIRS)):
        raise ValueError(f"{arm} 的训练和终测回执不完整")
    if arm == "both":
        verify_guidance(final)
    status("一组完成", arm=arm, episodes=final["episode"], updates=final["updates"])


def run_guided_if_settled():
    try:
        run_arm("both")
    except subprocess.CalledProcessError as error:
        if error.returncode != 75:
            raise
        status("在线组等待核账")
        return False
    return True


def run_paired_arms():
    if relay_ready() and run_guided_if_settled():
        run_arm("baseline")
        return
    run_arm("baseline")
    while True:
        status("等待正式教师中继")
        while not relay_ready():
            if (ROOT / "teacher-queue" / "stop").exists():
                raise RuntimeError("教师队列已停止，双关组结果已保留")
            time.sleep(30)
        if run_guided_if_settled():
            return
        time.sleep(30)


def main():
    for name, sha in read(ROOT / "code.sha256.json").items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != sha:
            raise ValueError(f"实验入口已发生变更 {name}")
    status("纯 SFT 对照")
    while (rows := sft_results()) is None:
        pid = (ROOT / "sft.pid").read_text().strip()
        if not Path("/proc", pid).exists():
            raise RuntimeError("SFT 分片已退出，尚缺配对回执")
        time.sleep(10)
    target = ROOT / "sft-summary.json"
    output = dict(trials=rows, episodes=len(rows), successes=sum(r["success"] for r in rows),
                  initial_states=30, seeds=SEEDS, teacher_calls=0)
    target.write_text(json.dumps(output, indent=2) + "\n")
    run_paired_arms()
    status("全部完成")


if __name__ == "__main__":
    with (ROOT / "campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            main()
        except Exception as exc:
            status("中断", detail=str(exc))
            raise
