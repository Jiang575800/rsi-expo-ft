"""在本次实验的独立目录内汇总已经完成的配对，不改变任务数据。"""

import hashlib
import json
import zipfile
from pathlib import Path

out = Path(__file__).resolve().parent


def check(b):
    return hashlib.sha256(b).hexdigest()


def finish():
    rows = json.loads((out / "plan.json").read_text())
    files = sorted((out / "pairs").glob("*.json"))
    assert {f.name for f in files} == {
        f"{r['j']:02d}-{r['t']:03d}-{n:02d}.json"
        for r in rows
        for n in range(18 if r["anchor"] else 3)
    }
    assert len(files) == 642
    joined = b"".join(f.read_bytes() for f in files)
    assert len(joined.splitlines()) == 642
    names = ["plan.json", "validation.json", "original.npz", "prep.log", "gpu.csv"]
    names += sorted(f.name for f in out.glob("egl-*.json"))
    for prefix, n in [("w", 15), ("pilot", 3), ("p", 3)]:
        for i in range(n):
            name = f"{prefix}{i}.log"
            log = (out / name).read_text()
            assert "Traceback" not in log
            assert ("DONE " if prefix == "p" else "OK ") in log
            names.append(name)
    sources = ["prepare.py", "policy.py", "start.sh", "branch.py", "workers.sh", "monitor.sh", "verify.py", "bundle.py"]
    data = {n: (out / n).read_bytes() for n in names}
    data["pairs.jsonl"] = joined
    data["sha.json"] = (
        json.dumps(
            dict(
                files={n: check(v) for n, v in data.items()},
                code={n: check((out / n).read_bytes()) for n in sources},
            ),
            sort_keys=True,
            indent=2,
        )
        + "\n"
    ).encode()
    file = out / "result.zip"
    with zipfile.ZipFile(file, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for k, v in data.items():
            z.writestr(k, v)
    print(len(file.read_bytes()), check(file.read_bytes()))


if __name__ == "__main__":
    finish()
