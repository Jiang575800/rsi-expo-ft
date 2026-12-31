"""C0 任务计划、只读校验、单任务训练与同卡轮换。"""
import argparse
import ast
import base64
import hashlib
import json
import os
import subprocess
import time

from protocol import (BASE, NAMES, OUTPUT, PLAN, PY, ROOT, SEED, SIM, SOURCES,
                      SRC, STOPS, X, argv, digest, env, load, need, run, save)


def check_source():
    # 仅解析训练入口，不导入 JAX，也不执行作者代码。
    from rounds_egl import generator_code

    for name, expected in SOURCES["files"].items():
        path = SRC / name
        need(path.is_file() and digest(path) == expected, f"缺少锁定源码或摘要不同 {name}")
    body = (SRC / "train_robo.py").read_text(encoding="utf-8")
    (main,) = [n for n in ast.parse(body).body
               if isinstance(n, ast.FunctionDef) and n.name == "main"]
    generator_code(ast.get_source_segment(body, main))
    for task in NAMES:
        options = dict(flag.split("=", 1) for flag in argv(task)[1:])
        need(int(options["--libero_task_id"]) == task, "任务号不一致")
        need(int(options["--max_steps"]) == STOPS[task], "任务预算不一致")
        need(int(options["--eval_episodes"]) == PLAN["eval_trials"], "测试局数不一致")
        need(int(options["--eval_interval"]) == PLAN["eval_interval"], "测试间隔不一致")
    print(f"已核对 {len(SOURCES['files'])} 个源码文件、入口补丁和五组参数。")


def check_assets():
    # 对照锁定的上游树，使用工作区真实字节校验，不只检查版本号。
    check_source()
    for path, name in ((SIM, "LIBERO"), (ROOT / "lerobot", "lerobot")):
        commit = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"])
        need(commit.decode().strip() == SOURCES[name], f"{name} 版本不符")
    tracked = subprocess.check_output(
        ["git", "-C", str(SIM), "ls-files", "-z", "--", "libero/libero/"])
    blobs = {}
    for key in tracked.decode().split("\0"):
        if not key:
            continue
        raw = (SIM / key).read_bytes()
        blob = b"blob " + str(len(raw)).encode() + b"\0" + raw
        blobs[key] = hashlib.sha1(blob).hexdigest()
    tree = hashlib.sha256(json.dumps(blobs, sort_keys=True).encode()).hexdigest()
    need(tree == SOURCES["libero_tree"], "LIBERO 工作区文件与历史运行不同")
    for name, path in (
        ("metadata", BASE / "params/_METADATA"),
        ("norms", BASE / "assets/physical-intelligence/libero/norm_stats.json"),
        ("tokenizer", ROOT / "openpi-cache/big_vision/paligemma_tokenizer.model"),
    ):
        need(digest(path) == SOURCES[name], f"基础资源不符 {name}")
    import google_crc32c

    for key, obj in load(X / "pi05-lock.json")["objects"].items():
        path = BASE / key
        need(path.stat().st_size == obj["bytes"], f"权重长度错误 {key}")
        crc = google_crc32c.Checksum()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(2**22), b""):
                crc.update(block)
        need(base64.b64encode(crc.digest()).decode() == obj["crc32c"], f"权重损坏 {key}")
    print(f"已核对 LIBERO 的 {len(blobs)} 个文件及模型资产。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("plan", help="仅列出五项原始计划")
    sub.add_parser("verify-source", help="只读检查上游源码和入口变换")
    sub.add_parser("check", help="使用 CPU 检查资产、任务、模型和回放兼容性")
    train = sub.add_parser("train", help="在指定物理 GPU 运行一项或轮换多项")
    train.add_argument("--gpu", type=int, required=True)
    train.add_argument("--tasks", type=int, nargs="+", choices=sorted(NAMES), required=True)
    args = parser.parse_args()
    if args.action == "plan":
        print(f"Plain EXPO / LIBERO-90 · 训练种子 {SEED}")
        for gpu, tasks in PLAN["devices"].items():
            for t in tasks:
                print(f"GPU {gpu}  任务 {t:2}  计划 {STOPS[t]:5} 步  {NAMES[t]}")
        return
    if args.action == "verify-source":
        check_source()
        return
    need(os.environ.get("C0_ROOT"), "请设置 C0_ROOT 指向本地资产目录")
    if args.action == "check":
        check_assets()
        for name in ("check.py", "compressed.py"):
            subprocess.run([str(PY), "-B", str(X / name)], cwd=SRC, env=env(), check=True)
        return

    os.umask(0o077)
    need(os.environ.get("C0_OUTPUT"), "请设置仓库外的 C0_OUTPUT")
    need(not OUTPUT.is_relative_to(X), "输出目录不能位于代码目录内")
    need(args.gpu >= 0 and len(set(args.tasks)) == len(args.tasks), "显卡编号无效或任务重复")
    need(not (OUTPUT / "PAUSE").exists(), "输出目录已有 PAUSE")
    need(all(not run(t).exists() for t in args.tasks), "已有同名运行，换用新的输出目录")
    check_assets()
    for t in args.tasks:
        run(t).mkdir(parents=True, exist_ok=False)
        save(run(t) / "start.json", dict(task=t, gpu=args.gpu, time=time.time(),
                                         seed=SEED, argv=argv(t)), once=True)
    cmd = [str(PY), "-B", "-u", str(X / "rounds_egl.py"), str(args.gpu),
           *map(str, args.tasks)]
    return subprocess.run(cmd, cwd=SRC, env=env(args.gpu)).returncode


if __name__ == "__main__":
    raise SystemExit(main())
