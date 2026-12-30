"""只读取既有候选原件，核对远端和封存哈希，不写远程环境。"""

import base64
import hashlib
import json
import re
import subprocess
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

raw = Path("../../../../raw/data/RSI在线引导2026-12-19/零API")
saved = Path("原现场")
source = "/trisol/output/rsi-task1-zero-api-1213/证据/待核验候选"
lock = json.loads((raw / "锁定快照.json").read_bytes())["snapshot_sha256"]
allkeys = json.loads((raw / "待人工核验.json").read_bytes())["candidates"]
keys = list(json.loads((raw / "人工核验.json").read_bytes())["judgments"])
keys = sorted(keys) + [k for k in allkeys if k not in keys]
assert len(keys) == len(set(keys)) == 67 and set(allkeys) == set(keys)
assert all(re.fullmatch(r"\d\d-42-\d{3}", k) for k in keys)
saved.mkdir(exist_ok=True)
cmd = ["bohr", "trisol", "train", "exec", "__RSI_JOB_PRIMARY__", "--team", "__RSI_TEAM_PRIMARY__", "--", "python3", "-B", "-c"]


def line(prog):
    stdout = subprocess.check_output(
        cmd + [prog], text=True, timeout=55, stderr=subprocess.DEVNULL
    )
    return next(x[4:] for x in stdout.splitlines() if x.startswith("RSI "))


def chunk(q):
    i, names, offset, amount = q
    prog = f"""from pathlib import Path
import base64,zlib,hashlib,json
files=[(Path({source!r})/n).read_bytes() for n in {names!r}]
data=b''.join(files)
chunk=data[{offset}:{offset + amount}]
print('RSI '+json.dumps([[len(f) for f in files],[hashlib.sha256(f).hexdigest() for f in files],base64.b64encode(zlib.compress(chunk,1)).decode()]))"""
    for tries in range(4):
        try:
            sizes, hashes, b = json.loads(line(prog))
            data = zlib.decompress(base64.b64decode(b, validate=True))
            assert len(data) == min(amount, max(0, sum(sizes) - offset))
            return i, sizes, hashes, data
        except (
            AssertionError,
            subprocess.SubprocessError,
            ValueError,
            zlib.error,
            StopIteration,
        ):
            if tries == 3:
                raise RuntimeError(names[0]) from None
            time.sleep(1 + tries)


def save(names, sizes, hashes, body):
    assert sum(sizes) == len(body)
    offset = 0
    for name, size, digest in zip(names, sizes, hashes):
        data = body[offset : offset + size]
        offset += size
        assert hashlib.sha256(data).hexdigest() == digest
        k, ext = name.split(".")
        if k in lock:
            assert digest == lock[k][ext]
        if ext == "json":
            assert json.loads(data)["candidate"] == k
        else:
            assert data.startswith(b"\x89PNG")
        f = saved / name
        if f.exists():
            assert f.read_bytes() == data
        else:
            with f.open("xb") as fp:
                fp.write(data)
        table[name] = digest
    print(names[0], len(table), flush=True)


if __name__ == "__main__":
    table = {}
    manifest = Path("原件校验.json")
    if manifest.exists():
        table = json.loads(manifest.read_text())["sha256"]

    def persist():
        manifest.write_text(
            json.dumps(
                {"作业": "__RSI_JOB_PRIMARY__", "目录": source, "sha256": table},
                indent=2,
                ensure_ascii=False,
            )
        )

    jobs = []

    def valid(name):
        f = saved / name
        return f.exists() and hashlib.sha256(f.read_bytes()).hexdigest() == table.get(
            name
        )

    for n in range(0, len(keys), 4):
        names = [k + ".json" for k in keys[n : n + 4] if not valid(k + ".json")]
        if names:
            jobs.append((names, 1))
    for k in keys:
        if not valid(k + ".png"):
            jobs.append(([k + ".png"], 3))
    size = 183000
    with ThreadPoolExecutor(4) as pool:
        results = iter(
            pool.map(
                chunk,
                [(j, names, j * size, size) for names, num in jobs for j in range(num)],
            )
        )
        for names, num in jobs:
            pieces = [next(results) for i in range(num)]
            _, sizes, hashes, _ = pieces[0]
            while sum(sizes) > size * len(pieces):
                pieces.append(chunk((len(pieces), names, len(pieces) * size, size)))
            assert all((i, sizes, hashes) == row[:3] for i, row in enumerate(pieces))
            save(names, sizes, hashes, b"".join(t[-1] for t in pieces))
            persist()
    assert len(table) == 134
