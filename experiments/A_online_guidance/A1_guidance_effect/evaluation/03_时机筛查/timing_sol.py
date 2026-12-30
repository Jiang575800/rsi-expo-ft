"""离线复核 12 月 21 日正式试验的 Sol 选择。只读取封存证据，不加载策略或调用教师。"""

import hashlib
import json
import sys
from pathlib import Path

import sparse as s
from sparse import require

try:
    import online_sol
except ModuleNotFoundError as exc:
    if exc.name != "online_sol":
        raise
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "在线引导复核-20261220"))
    import online_sol


SEEDS = (142, 242)
INITS = range(20, 50)
# 客户端原始 answers/full-*.json 按场景名合并的摘要，独立于执行端的回放副本。
FULL_SHA = "82e4b24b5c583f1d1d976650539907f39b6ed9266c87164f35be41a9786809f0"


def _digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def _receipts(root):
    db = {}
    for file in sorted((root / "decisions").glob("pack*.json")):
        pack = s._read(file)
        require(file.stem == "pack" + _digest(pack)[:14], "回执包摘要错误")
        for name, rows in pack.items():
            require(db.setdefault(name, rows) == rows, "同名场景有不同回答")
    index = s._read(root / "control/receipt_index.json")
    require(_digest(db) == index["决策摘要"], "云端决策集与客户端回执不符")
    full = {name: rows for name, rows in db.items() if name.startswith("full-")}
    require(set(full) == {f"full-{k}-{i:02d}" for k in SEEDS for i in INITS}
            and _digest(full) == FULL_SHA, "正式集不完整或原始回执有变")
    ledger = {}
    for line in (root / "trials/Sol请求.jsonl").read_bytes().splitlines():
        row = json.loads(line)
        if row["status"] == "completed" and row["call"].startswith("strict-"):
            require(row["call"] not in ledger, "请求账本重复计入同一次响应")
            ledger[row["call"]] = row
    used = set()
    for rows in full.values():
        for answer in rows:
            call = "strict-" + str(answer["call"])
            require(call not in used and ledger.get(call) == dict(answer, call=call),
                    "原始选令与真实请求账本不符")
            used.add(call)
    return full


def _pair(folder, seed, init):
    runs = []
    idx = init - 20
    for arm in "AC":
        run = s._read(folder / "episodes" / f"{idx:04d}-{arm}.json")
        event = run["event"]
        require((event["stage"], event["seed"], event["index"], event["init"],
                 event["policy_seed"], event["arm"], event["cap"], event["entry"],
                 event["length"], event["version"]) ==
                ("full", seed, idx, init, seed, arm, 250, list(s.ENTRY), 50, s.VERSION),
                "历史轨迹批次、场景或策略不符")
        s._validate(run, event, None)
        runs.append(run)
    a, c = runs
    pair = s.check_pair(a, c)
    require(pair["ok"] and pair["first_prompt_diff"] == c["cut"],
            f"A/C 动作键、文本或共同前缀不符 {seed}/{init} {pair['issues']}")
    return a, c


def _observation(obs, a):
    meta = s._read(obs / "complete.json")
    path = s._read(obs / "path.json")
    n = min(a["step"], max(s.ENTRY))
    available = [t for t in s.ENTRY if t < a["step"]]
    require((meta["stage"], meta["seed"], meta["init"], meta["steps"], meta["checks"]) ==
            ("full", a["seed"], a["init"], n, available), "预采场景或可询问时刻错误")
    require(path["keys"] == [b["key"] for b in a["blocks"] if b["step"] < n]
            and path["rows"] == [[v["action"], v["state"]] for v in a["rows"][:n]],
            "画面预采与 A 的动作键、动作或状态不一致")
    return available


def _case(root, seed, init, answers):
    folder = root / "trials" / f"full-{seed}"
    obs = root / "obs" / f"full-{seed}-{init:02d}"
    frames = folder / "frames" / f"{init - 20:04d}-C"
    a, c = _pair(folder, seed, init)
    available = _observation(obs, a)
    cut = c["cut"]
    expected = [t for t in available if cut is None or t <= cut]
    choices = ["PUT" if t == cut else "MAIN" for t in expected]
    require([row["step"] for row in answers] == expected
            and [row["choice"] for row in answers] == choices
            and [row["step"] for row in c["decisions"]] == expected,
            "未按首次 PUT 或终局截断询问序列")
    hashes = []
    for raw, decision in zip(answers, c["decisions"]):
        t = raw["step"]
        require((raw["seed"], raw["init_id"], raw["mode"], raw["status"], raw["cached"],
                 raw["model"], raw["actual_model"], raw["effort"], raw["version"]) ==
                (seed, init, "entry", "completed", False, "gpt-6.2-sol", "gpt-6.2-sol",
                 "low", online_sol.VERSION), "非原始 Sol low 有效回执")
        imgs = [(obs / f"{t - lag}.png").read_bytes() for lag in (20, 10, 0)]
        ids = [hashlib.sha256(img).hexdigest() for img in imgs]
        require(s._read(obs / f"{t}.json") ==
                dict(init_id=init, seed=seed, step=t, sha=ids), "预采三帧摘要不符")
        require(all((frames / f"{t:03d}-{j}.png").read_bytes() == img
                    for j, img in enumerate(imgs)), "实际执行画面与预采不符")
        digest = _digest(online_sol.make_request("entry", imgs))
        require(digest == raw["request_hash"], "三帧、提示或模型请求摘要不符")
        replay = dict(raw, cached=True, replayed=True, frames_sha256=ids,
                      wait_seconds=decision["wait_seconds"])
        require(decision == replay == s._read(frames / f"{t:03d}.json"),
                "C 组轨迹、逐次回放和原始回执不符")
        hashes.append(digest)
    return dict(cut=cut, checks=expected, choices=choices, hashes=hashes)


def load_choices(root: Path) -> dict:
    """返回 {(原动作种子, 初态): {cut, checks, choices, hashes}}，摘要对应三帧完整请求。"""
    root = Path(root)
    require(s.ENTRY == (85, 100, 115, 140, 165) and s.BLOCK == 5, "旧版询问时点有变")
    db = _receipts(root)
    return {(seed, init): _case(root, seed, init, db[f"full-{seed}-{init:02d}"])
            for seed in SEEDS for init in INITS}
