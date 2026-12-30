"""在线采集封存后启动撤教师对照。本地视觉标注、物理验证与云端训练有先后约束。"""

import time
import deploy, label, verify
from agents import LOG, HERE, auth
from contract import schedule


def run():
    auth()
    for name in ("learn.py", "contract.py"):
        deploy.upload(HERE / name)
    limit = time.monotonic() + 1800
    while not (LOG / "episodes.zip").is_file():
        if time.monotonic() > limit:
            raise TimeoutError("等待本轮引导轨迹")
        time.sleep(2)
    state = deploy.remote(
        """print('LEARNED' if (w/'learn.pid').exists() else 'READY' if (w/'worker.done').exists() else 'PENDING')"""
    )
    if "READY" in state:
        deploy.launch("learn")
    elif "LEARNED" not in state:
        raise RuntimeError("云端未完成采集")
    label.run(False)
    while not (LOG / "records.zip").is_file():
        if time.monotonic() > limit:
            raise TimeoutError("等待完整记录")
        time.sleep(1)
    print("配对复核", verify.collection(), flush=True)
    results = verify.check_labels()
    print("训练候选", [(w["init"], w["event"]) for w in results["windows"]], flush=True)
    print("本次采样", schedule(results["windows"]), flush=True)
    deploy.upload(LOG / "answer-labels.json")
    print("标注已提交", flush=True)
    while True:
        state = deploy.remote("""os.chdir(w)
for _ in range(24):
 if Path("learn.done").exists():print("SUCCESS");break
 if not Path("/proc/"+Path("learn.pid").read_text()).exists():print("FAILED");break
 time.sleep(1)
print(Path("learn.log").read_text(errors='replace')[-360:])""")
        print(state, flush=True)
        if "SUCCESS" in state:
            break
        if "FAILED" in state:
            raise RuntimeError("学习或评测中断")
    label.get("verified.zip")
    print("撤教师核验", verify.verify()["counts"])


if __name__ == "__main__":
    run()
