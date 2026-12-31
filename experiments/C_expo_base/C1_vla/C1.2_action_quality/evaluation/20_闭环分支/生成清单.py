"""任务5同状态闭环分支。近物五步块全取，其余三阶段逐局均匀抽一块。"""

import hashlib
import json
import random
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
VAULT = next(p for p in HERE.parents if (p / "00_HOME.md").is_file())
OLD = HERE.parent / "任务5双关审计-20261214"
SKIP = HERE.parent / "任务5五步跳过复演-20261215"
SEG = HERE.parent / "任务5成功局动作质量-20261214"
SEED = 20261216
ANCHORS = {(2, 60), (2, 65), (15, 60), (15, 85), (25, 65), (25, 75)}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def skip_records():
    manifest = read(SKIP / "证据清单.json")
    records = {}
    for filename, expected in manifest["散列"].items():
        data = (VAULT / manifest["收录位置"] / filename).read_bytes()
        assert hashlib.sha256(data).hexdigest() == expected
        for line in data.decode().splitlines():
            if line.startswith("DATA "):
                rec = json.loads(line[5:])
                assert rec["局"] not in records
                records[rec["局"]] = rec
    return records


def build():
    rng = random.Random(SEED)
    segments = sorted(read(SEG / "分段复核.json")["记录"], key=lambda r: r["局"])
    original = {r["训练局"]: r for r in read(OLD / "示范与成功局.json") if "训练局" in r}
    replay = skip_records()
    raw = VAULT / read(OLD / "证据清单.json")["收录位置"]
    path = raw / "rsi-next-task5-prep-1210/baseline-180/runs/baseline/episodes.jsonl"
    episodes = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    batches = read(OLD / "固定回放对照.json")["原样B"]
    freq = {n: Counter(i for batch in batches[:n] for i in batch) for n in (130, 264)}
    old_rows = {(r["局"], r["动作"][0]-1): r for r in read(SKIP / "分组与动作暴露.json")["逐分支"]}
    result = []
    for seg in segments:
        j = seg["局"]
        ep, rec, src = episodes[j-1], replay[j], original[j]
        assert ep["init_id"] == seg["初态"] == rec["初态"]
        assert src["动作散列"] == rec["动作散列"]
        assert ep["steps"] == seg["完成"] == src["步数"]
        variants = {v["跳前步"]: v for v in rec["分支"]}
        offset = 5399 + ep["step"] - ep["steps"]
        assert [freq[264][offset+i] for i in range(ep["steps"])] == seg["BC起点频数"]
        # 将每次十步窗实际包含的动作位置逐一计数，排除局尾填充。
        exposure = {}
        for n, counts in freq.items():
            exposure[n] = [sum(counts[offset+s] for s in range(max(0, i-9), i+1))
                           for i in range(ep["steps"])]
        bounds = [0, seg["接近"], seg["提起"], seg["入屉"], seg["完成"]]
        for phase, start, end in zip(("接近", "近物", "搬运", "关屉"), bounds, bounds[1:]):
            # t 是已执行步数。要求第 t+5 步后的状态也在记录中，才能核对五步路径。
            eligible = range((start+4)//5*5, min(end, ep["steps"]-1)-4, 5)
            assert len(eligible) > 0
            for t in eligible if phase == "近物" else [rng.choice(eligible)]:
                v = variants.get(t)
                row = dict(j=j, t=t, init=ep["init_id"], sha=rec["动作散列"], phase=phase,
                           anchor=(j,t) in ANCHORS, pose=v["分支位置速度散列"] if v else None,
                           skip=(v["成功步"] is not None) if v else None,
                           b130=sum(exposure[130][t:t+5]), b264=sum(exposure[264][t:t+5]),
                           low=t in src["低位移窗口起点"])
                if v:
                    prev = old_rows[j, t]
                    assert len(row["pose"]) == 64
                    assert row["skip"] == (prev["成功步"] is not None)
                    assert (row["b130"], row["b264"]) == (prev["B130"]["位置"], prev["B264"]["位置"])
                result.append(row)
    assert len({(r["j"], r["t"]) for r in result}) == len(result) == 184
    assert Counter(r["phase"] for r in result) == {"近物":103, "接近":27, "搬运":27, "关屉":27}
    assert {(r["j"],r["t"]) for r in result if r["anchor"] and r["low"]} == ANCHORS
    assert all(r["pose"] is not None for r in result if r["phase"] == "近物")
    return result


if __name__ == "__main__":
    output = HERE / "plan.json"
    payload = (json.dumps(build(), ensure_ascii=False, indent=2) + "\n").encode()
    if output.exists():
        assert output.read_bytes() == payload, "既有清单与复算不同，请先核查。"
    else:
        output.write_bytes(payload)
    print("清单 SHA256", hashlib.sha256(payload).hexdigest())
