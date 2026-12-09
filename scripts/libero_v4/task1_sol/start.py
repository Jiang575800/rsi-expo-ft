import os
import subprocess
import sys
from pathlib import Path

os.umask(0o077)
root = Path(__file__).resolve().parent
key = sys.stdin.readline().strip()
assert key.startswith("sk-") and not any(c.isspace() for c in key)
with (root / "controller.log").open("ab") as log:
    p = subprocess.Popen(
        [sys.executable, "-Bu", str(root / "queue_task1.py")],
        cwd=root / "sol-code",
        stdin=subprocess.PIPE,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    p.stdin.write((key + chr(10)).encode())
    p.stdin.close()
    print("PID", p.pid)
