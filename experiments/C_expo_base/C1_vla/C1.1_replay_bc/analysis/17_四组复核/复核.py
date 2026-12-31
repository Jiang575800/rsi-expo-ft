"""对任务 5 的四组离线 BC 阶段快照做逐初态复算。只读文件，向标准输出写 JSON。"""
from collections import Counter
from pathlib import Path
from statistics import median, mean
from math import comb, isclose, isfinite
import hashlib
import json

here = Path(__file__).resolve().parent
vault = next(p for p in here.parents if (p / "00_HOME.md").is_file())
old = here.parent / "任务5双关审计-20261214"
def read(p):
    return json.loads(p.read_text(encoding="utf8"))

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

manifest = read(here/"证据清单.json")
root = vault / manifest["收录位置"]
for path, (size, sha) in manifest["文件"].items():
    assert (root/path).stat().st_size == size and digest(root/path) == sha
previous = vault / read(old/"证据清单.json")["收录位置"] / "rsi-next-task5-prep-1210"
episodes = list(map(json.loads, (previous/"baseline-180/runs/baseline/episodes.jsonl").read_text().splitlines()))
plan = old/"固定回放对照.json"
data = read(plan)
a, b, c = (data[k] for k in ("仅示范A", "原样B", "局部替换C"))
assert b == read(old/"抽样复核.json")["回放起点"][:264]
assert all(len(seq) == 264 and all(len(row) == 65 for row in seq) for seq in (a,b,c))
meta = {}
for tr in read(old/"示范与成功局.json"):
    number = tr.get("训练局", 0)
    if not 1 <= number <= 67:
        continue
    ep = episodes[number-1]
    assert ep["success"] and ep["steps"] == tr["步数"]
    for i in range(ep["steps"]):
        index = 5399 + ep["step"] - ep["steps"] + i
        meta[index] = (number, i >= tr["入屉"][0][0], i % 5,
                       sum(i+1 < t <= i+10 for t in tr["夹爪符号切换步"]) >= 2,
                       i+10 <= ep["steps"])
changes = []
for u, rows in enumerate(zip(a,b,c), 1):
    ep = next(e for e in episodes if e["updates"] >= u)
    for col, (x,y,z) in enumerate(zip(*rows)):
        assert 0 <= x < 5399
        if y < 5399:
            assert x == y == z
            continue
        assert max(y,z) < 5399 + ep["step"] - 5
        assert meta[y][:3] == meta[z][:3] and not meta[z][3]
        assert (y != z) == meta[y][3]
        if y != z:
            assert meta[y][4] and meta[z][4]
            changes.append([u,col,y,z])
assert changes == data["变更明细"] and not data["未匹配"]

def count(seq):
    all_draws = [i for batch in seq for i in batch]
    online = [i for i in all_draws if i >= 5399]
    return dict(总数=len(all_draws), 在线=len(online), 不同起点=len(set(all_draws)),
                在线不同起点=len(set(online)), 在线轨迹数=len({meta[i][0] for i in online}))

sampling = dict(A=count(a), B=count(b), C=count(c), 替换数量=len(changes),
                替换前起点数=len({r[2] for r in changes}), 替换后起点数=len({r[3] for r in changes}),
                移动步数=Counter(abs(r[3]-r[2]) for r in changes),
                替换所涉训练局=Counter(meta[r[2]][0] for r in changes),
                B分段={f"{l+1}–{r}":count(b[l:r]) for l,r in [(0,32),(32,64),(64,130),(130,264)]})
ids = list(range(20,50))
runs = root/"runs"
training, tests = {}, {}
for group in "ABCD":
    folder = runs/group
    pre = read(folder/"预检.json")
    assert pre["基座"] == read(runs/"A/预检.json")["基座"] and pre["清单散列"] == digest(plan)
    assert pre["组"] == group and pre["训练批量"] == 65 and pre["训练种子"] == pre["评估种子"] == 42
    assert pre["回放行数"] == (5399 if group=="A" else 17752) and pre["评估初态"] == ids
    updates = list(map(json.loads,(folder/"更新.jsonl").read_text().splitlines()))
    lr = 5e-6 if group=="D" else 5e-5
    for i, step in enumerate(updates,1):
        assert step["更新"] == i and isclose(step["学习率"],lr,rel_tol=1e-5)
        assert isfinite(step["损失"]) and isfinite(step["梯度范数"])
    if (folder/"完成.json").exists():
        end = read(folder/"完成.json")
        assert end["更新"] == len(updates) == 264 and end["Q与编辑器及温度更新"] == [0]*4
    training[group] = dict(更新记录=len(updates), 学习率=lr, 训练秒中位数=median(r["训练秒"] for r in updates))
    training[group]["分段训练损失均值"] = {
        f"{l+1}–{r}": mean(s["损失"] for s in updates[l:r])
        for l,r in [(0,32),(32,64),(64,130),(130,264)] if r <= len(updates)}
    for p in sorted(folder.glob("评估-*.json")):
        item = read(p)
        n = item["更新"]
        assert item["组"] == group and n <= len(updates) and (n or group=="A")
        info = item["评估"]
        assert info["sft_only"] and info["teacher_calls"] == 0 and info["split"]=="test"
        rows = item["逐局"]
        assert [r["初态"] for r in rows] == ids and item["局数"] == len(ids)
        assert [(r["初态"],r["整任务成功"],r["步"]) for r in rows] == [
            (r["init_id"],r["success"],r["steps"]) for r in info["tasks"]["libero90_task_5"]["trials"]]
        assert sum(r["整任务成功"] for r in rows) == item["整任务成功"]
        for k in ("入屉","关屉"):
            assert sum(r[k] is not None for r in rows) == item["曾"+k]
        tests[group+str(n)] = rows
orig = read(vault/"raw/data/RSI长程基座2026-12-12/任务5/中间检查点-12353/仅VLA首候选.json")
assert orig["原评估"]["sft_only"] and orig["原评估"]["split"] == "test" and orig["原评估"]["teacher_calls"] == 0
tests["在线264"] = [dict(初态=r["初态"], 入屉=r["首次达成步"][0], 关屉=r["首次达成步"][1],
                        整任务成功=r["成功"], 步=r["动作步"]) for r in orig["子目标轨迹"]]
prior = read(previous/"mixed-sft-holdout-stages-30/配对结果.json")
tests["起点旧复测"] = [dict(初态=r["init_id"], 入屉=r["first_stage_steps"]["in"], 关屉=r["first_stage_steps"]["close"],
                          整任务成功=r["success"], 步=r["steps"]) for r in (x["初始SFT"] for x in prior["逐局"])]

def summarize(rows):
    assert [r["初态"] for r in rows] == ids and all(0 < r["步"] <= 200 for r in rows)
    ok = [r for r in rows if r["整任务成功"]]
    late = [r for r in rows if r["入屉"] is not None and r["入屉"] > 150]
    never = [r for r in rows if r["入屉"] is None]
    return dict(成功=len(ok), 曾入屉=30-len(never), 未入屉=[r["初态"] for r in never],
                曾关未入=[r["初态"] for r in never if r["关屉"] is not None],
                入屉未完成={r["初态"]:r["入屉"] for r in rows if r["入屉"] is not None and not r["整任务成功"]},
                至150步已入屉=30-len(never)-len(late), 其中完成=sum(r["入屉"]<=150 for r in ok),
                不同步数内曾入屉={t:sum(r["入屉"] is not None and r["入屉"]<=t for r in rows) for t in range(135,166,5)},
                成功局入屉至完成步数中位数=median(r["步"]-r["入屉"] for r in ok),
                首次入屉步均值未入记200=mean(200 if r["入屉"] is None else r["入屉"] for r in rows))

def paired(left,right):
    lost, won = [], []
    for r,s in zip(tests[left],tests[right]):
        if r["整任务成功"] != s["整任务成功"]:
            (lost if r["整任务成功"] else won).append(r["初态"])
    m = len(lost)+len(won)
    prob = min(1,2*sum(comb(m,k) for k in range(min(len(lost),len(won))+1))/2**m)
    return dict(失=lost, 得=won, 双侧精确McNemar未校正=prob)

pairs = [("起点旧复测","A0"), ("在线264","B264"), ("B130","B264")]
for n in (32,64,130,264):
    for x,y in [("A0","A"),("A0","B"),("A0","C"),("A0","D"),("A","B"),("B","C"),("B","D")]:
        if y+str(n) in tests:
            pairs.append(("A0" if x=="A0" else x+str(n),y+str(n)))
diff = {l+"→"+r:paired(l,r) for l,r in pairs}
cases = [dict(初态=p["初态"], A入屉=p["入屉"], A入屉至完成=p["步"]-p["入屉"], B入屉=q["入屉"],
              B剩余步数=200-q["入屉"] if q["入屉"] is not None else None,
              原在线入屉=o["入屉"], 原在线成功=o["整任务成功"])
         for p,q,o in zip(tests["A264"],tests["B264"],tests["在线264"]) if p["初态"] in diff["A264→B264"]["失"]]
print(json.dumps(dict(抽样=sampling, 训练=training, 评估={k:summarize(v) for k,v in tests.items()},
                      成败配对=diff, A成B败逐初态=cases),ensure_ascii=False,indent=2))
