import fcntl
import json
import os
import subprocess
import sys
import time
import traceback

from expo_ft.subtasks import relay
from expo_ft.subtasks.teacher import (
    ASTRA_62_MODEL,
    DECISION_API,
    DECISION_MODEL,
    require_v4_menu_approval,
)
from scripts.libero_v4 import run

from report import arms, audit, budget, make, plan, read, root, spec, task

if not __debug__:
    raise RuntimeError("必须启用审核和费用校验")
os.umask(0o077)


def status(stage, **kw):
    obj = dict(stage=stage, pid=os.getpid(), time=time.strftime("%F %T %Z"), **kw)
    p = root / "queue-state.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False))
    tmp.replace(p)
    print(obj, flush=True)


def preflight():
    a = read(root / "authorized.json")
    assert a["aggregate_limit_usd"] == 35 and budget()["limit_microusd"] == 35000000
    assert (
        DECISION_API == "/v1/responses"
        and DECISION_MODEL == "gpt-6.2-sol"
        and ASTRA_62_MODEL == os.environ["RSI_TEACHER_MODEL"] == "gpt-6.2-astra"
    )
    assert relay.DECISION_BACKEND["model"] == DECISION_MODEL
    for arm in arms[1:]:
        d = root / "runs" / arm
        m = require_v4_menu_approval(d, task["main_command"], a["approvals"][arm])
        assert list(m) == ["MAIN", "CLOSE", "PUT"] and all(
            m.guidance["completion_conditions"][x] for x in ("CLOSE", "PUT")
        )
        assert m.guidance == read(root / "runs/both/menu-review.json")["guidance"]
        cmd = plan["commands"][arm]
        for k, on in spec["arms"][arm].items():
            assert ("--" + k + "_enabled" in cmd) == on
        assert "--config.pi05_weight_loader_path=" + spec["sft"]["receipt"]["params"] in cmd
        assert "--max_steps=10000" in cmd and "--libero_eval_episodes=30" in cmd and "--replan_steps=5" in cmd
    return a["approvals"]


def wait_free():
    while True:
        raw = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"], text=True
        )
        mem = {int(r.split(",")[0]): int(r.split(",")[1]) for r in raw.splitlines()}
        if all(mem[x] < 1024 for x in [0, 2, 3, 4, 5]):
            return
        time.sleep(30)


def finish(arm):
    result = audit(arm)
    run.json_once(root / (arm + ".verified.json"), result)
    status("终测已校验", arm=arm, result=result, budget=budget())


def runone(arm, key, approvals):
    d = root / "runs" / arm
    if (d / "training-summary.json").exists():
        return finish(arm)
    env = os.environ.copy()
    env.update(
        RSI_RENDER_REPORT=str(d / "renderer.json"),
        RSI_TEACHER_API_KEY=key,
        RSI_TEACHER_MENU_DIR=str(d / "menus"),
        RSI_V4_MENU_APPROVAL=approvals[arm],
        SOL_REVIEW=str(d / "menu-review.json"),
    )
    run.configure_stage_gpus(env, spec, arm)
    for attempt in range(2):
        b = budget()
        if b["reserved_microusd"] or b["blocked"] or b["remaining_microusd"] < 40000:
            raise RuntimeError("费用不足或待核账")
        wait_free()
        cmd = plan["commands"][arm].copy()
        if (d / "checkpoints").exists():
            cmd.append("--resume")
        path = root / f"{arm}-{time.time_ns()}.log"
        with path.open("xb") as log:
            p = subprocess.Popen(
                cmd,
                cwd=root / "sol-code",
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                pass_fds=(gpu.fileno(),),
            )
            status("训练及终测", arm=arm, child=p.pid, log=path.name, budget=b)
            rc = p.wait()
        if rc == 0:
            return finish(arm)
        tail = path.read_bytes()[-6000:].decode(errors="replace")
        if not any(
            x in tail
            for x in (
                "BeforeSubmission",
                "ConnectionResetError",
                "Temporary failure",
                "TimeoutError",
                "RemoteDisconnected",
                "AstraInputCountError",
            )
        ):
            break
        time.sleep(20)
    raise RuntimeError(f"{arm} 异常退出 {rc}，日志 {path.name}")


def main():
    global gpu
    lock = (root / "controller.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    approvals = preflight()
    if "--check" in sys.argv:
        print("预检通过", make())
        return
    key = sys.stdin.readline().strip()
    assert key.startswith("sk-") and not any(x.isspace() for x in key)
    status("等待双关释放五卡", arms=arms, budget=budget())
    gpu = (root / "gpu.lock").open("a")
    fcntl.flock(gpu, fcntl.LOCK_EX)
    failures = []
    for arm in arms:
        try:
            if arm == "baseline":
                finish(arm)
            else:
                runone(arm, key, approvals)
        except Exception as e:
            traceback.print_exc()
            failures.append(arm)
            status("本组未通过", arm=arm, reason=str(e)[:280])
            b = budget()
            if b["blocked"] or b["reserved_microusd"] or b["remaining_microusd"] < 40000:
                break
    (root / "results.json").write_text(json.dumps(make(), ensure_ascii=False, indent=2))
    status("四组完成" if not failures else "部分未完成", failed=failures, budget=budget())


if __name__ == "__main__":
    main()
