"""本地三个独立上下文。以结构化动作调用只读工具，云端不接收任何密钥。"""

import fcntl, hashlib, json, os, sys, time, subprocess, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "在线引导单卡-20261221"))
from sparse import MAIN, PUT

CLOSE = "close the top drawer of the cabinet"
MENU = dict(MAIN=MAIN, CLOSE=CLOSE, PUT=PUT)
LOG = HERE / "回执"
LIMIT = 64


def sha(data):
    return hashlib.sha256(data).hexdigest()


def pack(x):
    return json.dumps(
        x, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False
    ).encode()


def save(p, x):
    p.parent.mkdir(parents=True, exist_ok=True)
    data = pack(x)
    if p.exists():
        assert p.read_bytes() == data
        return
    tmp = p.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(p)


def auth():
    os.umask(0o077)


def txt(s):
    return s


def img(b):
    return b


def obj(**props):
    return dict(type="object", properties=props, required=list(props), additionalProperties=False)


def enum(*options):
    return dict(type="string", enum=options)


S = dict(type="string")
I = dict(type="integer")


def call(stage, key, items, schema):
    images = [x for x in items if isinstance(x, bytes)]
    prompt = (
        "只分析本请求附带的数据。不要执行命令、读取其他文件、联网或调用外部工具。按给定 JSON 结构返回结果，工具动作由外部仿真程序执行。图片按所列顺序附在请求中。\n"
        + "\n".join(x for x in items if isinstance(x, str))
    )
    meta = dict(prompt=prompt, schema=schema, images=[sha(x) for x in images], backend="codex-exec")
    digest = sha(pack(meta))
    dest = LOG / "calls" / stage / (key + ".json")
    if dest.exists():
        old = json.loads(dest.read_bytes())
        assert old["request"] == digest and old["thread_id"]
        return old["output"]
    LOG.mkdir(exist_ok=True)
    start = time.time()
    with (LOG / "codex_requests.jsonl").open("a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        if len(f.readlines()) >= LIMIT:
            raise RuntimeError("达到真实调用上限")
        print(pack(dict(stage=stage, key=key, time=start, request=digest)).decode(), file=f, flush=True)
    with tempfile.TemporaryDirectory(prefix="rsi-agent-") as td:
        p = Path(td)
        schemafile = p / "schema.json"
        schemafile.write_bytes(pack(schema))
        cmd = [
            "codex",
            "exec",
            "--ignore-user-config",
            "--ephemeral",
            "--skip-git-repo-check",
            "--sandbox",
            "read-only",
            "--disable",
            "apps",
            "--disable",
            "plugins",
            "--disable",
            "multi_agent",
            "--disable",
            "shell_tool",
            "-c",
            'model_reasoning_effort="low"',
            "--json",
            "--output-schema",
            str(schemafile),
        ]
        for i, b in enumerate(images):
            f = p / ("frame%02d" % i + (".png" if b.startswith(b"\x89PNG") else ".jpg"))
            f.write_bytes(b)
            cmd += ["-i", str(f)]
        res = subprocess.run(cmd + ["-"], input=prompt.encode(), capture_output=True, cwd=td, timeout=155)
        events = [json.loads(l) for l in res.stdout.splitlines() if l.startswith(b"{")]
        if res.returncode or not any(x.get("type") == "turn.completed" for x in events):
            print(stage, key, res.returncode, [x.get("type") for x in events], flush=True)
            import re

            for event in events:
                if event.get("type") == "error":
                    print(
                        re.sub(r"https?://\S+|[A-Za-z0-9_-]{24,}", "[省略]", event.get("message", ""))[
                            :260
                        ],
                        flush=True,
                    )
            raise RuntimeError("Codex 调用未完成")
        rid = next(e["thread_id"] for e in events if e["type"] == "thread.started")
        usage = next(e["usage"] for e in events if e["type"] == "turn.completed")
        msgs = [
            e["item"]["text"]
            for e in events
            if e["type"] == "item.completed" and e["item"].get("type") == "agent_message"
        ]
        out = json.loads(msgs[-1])
        assert set(out) == set(schema["properties"])
        entry = dict(
            stage=stage,
            key=key,
            request=digest,
            thread_id=rid,
            usage=usage,
            input=meta,
            seconds=round(time.time() - start, 3),
            time=start,
            output=out,
        )
        save(dest, entry)
        print(stage, key, entry["seconds"], out, flush=True)
        return out


def plan():
    spec = obj(action=enum("match_commands"), first=S, second=S, first_done=S, second_done=S)
    task = [
        txt(
            "你是机械臂规划员。将以下主令按执行顺序拆成两句独立的英文子命令。消除代词，明确物体和目的地。提供中文可观察完成条件。调用 match_commands 工具核对训练词表。主令为 "
            + MAIN
        )
    ]
    p = call("planner", "01_split", task, spec)
    # 训练词表供第二轮语义匹配，保留模型独立生成的原文。
    assert p["action"] == "match_commands" and p["first"].strip() and p["second"].strip()
    task.append(
        txt(
            "你的方案 "
            + pack(p).decode()
            + "\nmatch_commands 返回可用子令 "
            + pack({k: MENU[k] for k in ("PUT", "CLOSE")}).decode()
            + "。按语义把两项依次映射到对应 ID，有冲突就拒绝。返回每项的简短验收条件。"
        )
    )
    ans = call(
        "planner",
        "02_confirm",
        task,
        obj(
            action=enum("accept", "reject"),
            first=enum("PUT", "CLOSE"),
            second=enum("PUT", "CLOSE"),
            first_done=S,
            second_done=S,
        ),
    )
    assert (ans["action"], ans["first"], ans["second"]) == ("accept", "CLOSE", "PUT")
    result = dict(menu=MENU, plan=ans, generated=p, tool="match_commands")
    save(LOG / "plan.json", result)
    return result


if __name__ == "__main__":
    auth()
    print(plan())
