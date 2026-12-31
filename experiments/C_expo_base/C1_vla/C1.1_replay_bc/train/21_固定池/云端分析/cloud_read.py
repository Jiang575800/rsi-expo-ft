"""Codex Cloud 专用。本机阶段只测试固定读取和离线复核。"""

import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

SERVICE = "https://trisol.dp.tech"
VERSION = "v0.60.1"
SHA = {
    "amd64": "713fb253c6c94abf2fa1be46388219c12be1cd99618e5fecc5730ff82bd90617",
    "arm64": "c3549fcbd21ae733e960717b431a9eabc28fedb045d551f3a39ffc93d9e2c6c7",
}
BASE = Path.home() / ".rsi-task5-20261218"
BIN = BASE / "trisol"
SOURCE = Path(__file__).resolve().with_name("rsi_review.py")
JOB = "__RSI_JOB_PRIMARY__"
TEAM = "__RSI_TEAM_PRIMARY__"
SNAPSHOT = "/trisol/output/rsi-task5-fixed-1216/巡检记录/待同步.json"
READ = ("train", "exec", JOB, "--no-input", "--team", TEAM, "--", "cat", SNAPSHOT)
CURL = (
    "curl",
    "--disable",
    "--fail",
    "--silent",
    "--location",
    "--proto",
    "=https",
    "--proto-redir",
    "=https",
    "--connect-timeout",
    "12",
    "--max-time",
    "90",
)


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def arch():
    name = {"x86_64": "amd64", "aarch64": "arm64", "arm64": "arm64"}.get(
        platform.machine()
    )
    require(sys.platform == "linux" and name in SHA, "需使用受支持的 Linux 云电脑")
    return name


def checked(path):
    require(
        path.is_file() and not path.is_symlink(), "请先在当前私有云电脑中准备客户端"
    )
    require(
        hashlib.sha256(path.read_bytes()).hexdigest() == SHA[arch()],
        "程序摘要不匹配，停止执行",
    )


def public_check():
    r = subprocess.run(
        [*CURL, SERVICE + "/api/v1/cli/manifest"], capture_output=True, timeout=95
    )
    require(r.returncode == 0, "未能访问 Trisol 官方清单，请检查云端网络和 TLS")
    d = json.loads(r.stdout)
    require("linux/amd64" in d["download"]["platforms"], "服务清单格式不符")
    return "Trisol 公开服务可达，尚未验证作业权限"


def install():
    platform_name = arch()
    public_check()
    if not BIN.exists():
        with tempfile.TemporaryDirectory(dir=BASE) as work:
            tmp = Path(work) / "trisol"
            url = (
                SERVICE
                + f"/api/v1/cli/download/{VERSION}/linux/{platform_name}?variant=bohrium"
            )
            p = subprocess.run(
                [*CURL, "--output", str(tmp), url], capture_output=True, timeout=95
            )
            require(p.returncode == 0, "客户端下载失败，未安装")
            checked(tmp)
            tmp.chmod(0o700)
            os.link(tmp, BIN)
    checked(BIN)
    cmd = subprocess.run(
        [str(BIN), "version"], capture_output=True, env=private_env(), timeout=20
    )
    require(cmd.returncode == 0 and VERSION.encode() in cmd.stdout, "版本核验未通过")
    return "已验证 Trisol 客户端 " + VERSION + "，未发起登录"


def private_env():
    # 保留系统代理和证书。禁止默认继承已有其他团队的登录。
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.upper().startswith(("VOUCH_", "TRISOL_", "BOHR_"))
    }
    env.update(
        HOME=str(BASE),
        VOUCH_CONFIG_DIR=str(BASE / "vouch"),
        TRISOL_CONFIG_DIR=str(BASE / "config"),
        XDG_CONFIG_HOME=str(BASE / "xdg"),
    )
    return env


def read_one(prefix, env):
    r = subprocess.run(
        [*prefix, *READ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        env=env,
        timeout=60,
    )
    require(r.returncode == 0, "作业快照读取失败，请核验网络、Vouch 身份与作业权限")
    lines = r.stdout.splitlines()
    require(
        len(lines) in (1, 2)
        and (len(lines) == 1 or lines[1] == b"exit_code: 0")
        and len(lines[0]) <= 2000000,
        "读取回执不完整",
    )
    return lines[0]


def summarize(raw):
    p = subprocess.run(
        [sys.executable, "-I", "-B", str(SOURCE)],
        input=raw,
        capture_output=True,
        timeout=20,
    )
    require(p.returncode == 0, "本次快照未通过结构核验，暂停决策")
    d = json.loads(p.stdout)
    d["快照SHA256"] = hashlib.sha256(raw).hexdigest()
    return d


def main(args):
    os.umask(0o077)
    require(
        len(args) == 1 and args[0] in ("probe", "setup", "login", "review"),
        "只支持 probe、setup、login、review",
    )
    action = args[0]
    if action == "probe":
        return public_check()
    arch()
    BASE.mkdir(mode=0o700, exist_ok=True)
    require(
        not BASE.is_symlink()
        and BASE.stat().st_uid == os.getuid()
        and not BASE.stat().st_mode & 0o077,
        "需要独立私有目录",
    )
    if action == "setup":
        return install()
    checked(BIN)
    cli = [str(BIN), "--server", SERVICE]
    if action == "login":
        require(
            sys.stdin.isatty() and sys.stdout.isatty() and sys.stderr.isatty(),
            "只允许用户本人在私有可交互终端进行授权",
        )
        require(
            subprocess.run([*cli, "login"], env=private_env()).returncode == 0,
            "登录未成功",
        )
        return "请运行 review 核验作业访问"
    return summarize(read_one(cli, private_env()))


if __name__ == "__main__":
    try:
        result = main(sys.argv[1:])
        print(
            json.dumps(
                result, ensure_ascii=False, separators=(",", ":"), allow_nan=False
            )
        )
    except RuntimeError as exc:
        print(json.dumps({"状态": "未通过", "原因": str(exc)}, ensure_ascii=False))
        sys.exit(2)
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
        print('{"状态":"未通过","原因":"环境、网络或回执异常，暂不决策"}')
        sys.exit(2)
