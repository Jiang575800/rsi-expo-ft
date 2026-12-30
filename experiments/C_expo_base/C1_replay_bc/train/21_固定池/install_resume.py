"""安装这次实验专用的登录任务，不复制任何身份凭据。"""

import os
import plistlib
import shutil
import subprocess
import sys
from pathlib import Path

import mac_resume as app


def install():
    os.umask(0o077)
    if app.PLIST.exists() or app.BASE.exists():
        raise FileExistsError("同步任务已安装或已留存，禁止替换")
    app.BASE.mkdir(mode=0o700)
    for name in ("mac_resume.py", "sync_progress.py"):
        shutil.copyfile(Path(__file__).with_name(name), app.BASE / name)
    config = {
        "Label": app.LABEL,
        "ProgramArguments": [
            sys.executable,
            "-B",
            "-u",
            str(app.BASE / "mac_resume.py"),
        ],
        "WorkingDirectory": str(app.BASE),
        "EnvironmentVariables": {
            "PATH": "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
        },
        "RunAtLoad": True,
        "StartInterval": 180,
        "StandardOutPath": str(app.s.CACHE / "sync.log"),
        "StandardErrorPath": str(app.BASE / "errors.log"),
        "ProcessType": "Background",
    }
    data = plistlib.dumps(config)
    (app.BASE / app.PLIST.name).write_bytes(data)
    with app.PLIST.open("xb") as out:
        out.write(data)
    subprocess.run(["/usr/bin/plutil", "-lint", str(app.PLIST)], check=True)
    subprocess.run(
        ["/bin/launchctl", "bootstrap", f"gui/{os.getuid()}", str(app.PLIST)],
        check=True,
    )


if __name__ == "__main__":
    install()
