"""顺序运行四组独立 LoRA 训练，自动记录相同初态的配对结果。"""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
ORIGINAL = Path("/trisol/output/rsi-next-task5-prep-1210")
CODE = ORIGINAL / "baseline-code"
sys.path.insert(0, str(CODE))
from expo_ft.env.libero_gpu import configure_egl
from expo_ft.subtasks._storage import locked, write_json
from protocol import CHECKS, load_draws

def publish(stage, **details):
    state = {"阶段":stage, "队列进程":os.getpid(), "UTC秒":time.time(), **details}
    write_json(ROOT/"状态.json",state)
    print(json.dumps(state,ensure_ascii=False),flush=True)

def read(path):
    return json.loads(path.read_text())

def summarize(output):
    report = ["# 任务 5 独立 LoRA 固定回放对照", "",
              "四组使用同一混合 SFT 起点和相同的 30 个初态。0 次是共享的混合 SFT 结果。", "",
              "| 组 | 更新次数 | 曾入屉 | 整任务成功 |",
              "| --- | ---: | ---: | ---: |"]
    start = read(output/"A/评估-000.json")
    rows = {"0":{k:start[k] for k in ("局数","曾入屉","整任务成功")}}
    report.append(f"| 混合 SFT | 0 | {start['曾入屉']}/30 | {start['整任务成功']}/30 |")
    for group in ("A","B","C","D"):
        rows[group]={}
        for n in CHECKS[1:]:
            d = read(output/group/f"评估-{n:03d}.json")
            assert (d["组"],d["更新"],d["局数"]) == (group,n,30)
            initial_ids = [entry["初态"] for entry in d["逐局"]]
            if initial_ids != [entry["初态"] for entry in start["逐局"]]:
                raise ValueError("留出初态不一致")
            rows[group][str(n)]={k:d[k] for k in ("局数","曾入屉","整任务成功")}
            report.append(f"| {group} | {n} | {d['曾入屉']}/30 | {d['整任务成功']}/30 |")
    write_json(ROOT/"对照结果.json",rows)
    with (ROOT/"对照结果.md").open("x") as handle:
        handle.write("\n".join(report)+"\n")

def run():
    manifest = ROOT / "固定回放对照.json"
    load_draws(read(manifest))
    pause = read(ROOT.parent/"rsi-composite-freeze-1213/队列状态.json")
    if pause["阶段"] != "用户暂停" or 63 not in pause["待运行"]:
        raise RuntimeError("任务 63 暂停回执异常")
    print("固定回放清单 SHA-256",hashlib.sha256(manifest.read_bytes()).hexdigest(),flush=True)
    output = ROOT/"runs"
    source = read(ORIGINAL/"baseline-180/启动配置.json")["命令"][3:]
    remove = {"--output_dir","--run_name","--libero_episode_budget","--checkpoint_buffer","--checkpoint_model","--keep_period"}
    args = [arg for arg in source if arg.split("=",1)[0] not in remove]
    with locked(ROOT/"controller.lock"):
        for group in ("A","B","C","D"):
            usage = subprocess.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader"],text=True)
            if usage.strip():
                raise RuntimeError("Trisol 三卡有其他计算任务")
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="0,1,2", EXPO_FSDP_DEVICES="3",
                       RSI_BC_GROUP=group, RSI_RENDER_REPORT=str(ROOT/f"渲染-{group}.json"))
            configure_egl(env, {"render_gpu":2})
            log = ROOT/f"{group}-LoRA.log"
            with log.open("xb") as stream:
                command=[sys.executable,"-u",str(ROOT/"offline_bc.py"),*args,
                         f"--output_dir={output}",f"--run_name={group}","--keep_period=1"]
                process=subprocess.Popen(command,cwd=CODE,env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT)
                publish("独立 LoRA",组=group,子进程=process.pid,日志=log.name)
                rc=process.wait()
                if rc:
                    publish("实验出错",组=group,退出码=rc,日志=log.name)
                    raise RuntimeError(f"{group} 组退出码 {rc}")
                assert read(output/group/"完成.json")["更新"] == 264
                publish("小组完成",组=group)
        summarize(output)
        publish("四组对照完成")

if __name__ == "__main__":
    run()
