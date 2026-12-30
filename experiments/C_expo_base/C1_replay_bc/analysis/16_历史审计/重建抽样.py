"""只读复现 RSI 第四版的回放起点抽样，仅依赖 Python 3.10+ 和 NumPy。"""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np

# JAX 的 Threefry 2×32，按无符号 32 位整数加法溢出。两个输入可为广播数组。
def threefry(key, a, b):
    k0, k1 = (np.asarray(x, dtype=np.uint32) for x in key)
    keys = (k0, k1, k0 ^ k1 ^ np.uint32(0x1BD11BDA))
    a, b = np.asarray(a, np.uint32) + k0, np.asarray(b, np.uint32) + k1
    for i in range(5):
        for r in ((13, 15, 26, 6) if i % 2 == 0 else (17, 29, 16, 24)):
            a = a + b
            b = (b << np.uint32(r) | b >> np.uint32(32 - r)) ^ a
        a = a + keys[(i + 1) % 3]
        b = b + keys[(i + 2) % 3] + np.uint32(i + 1)
    return a, b

def split(key):
    a, b = threefry(key, 0, [0, 1])
    return (int(a[0]), int(b[0])), (int(a[1]), int(b[1]))

def bits(key, n):
    a, b = threefry(key, 0, np.arange(n, dtype=np.uint32))
    return a ^ b

def randint(key, n, span):
    # JAX int32 随机整数的高低两组 32 位随机比特。范围缩减保留 uint32 回绕语义。
    k1, k2 = split(key)
    x, y = bits(k1, n), bits(k2, n)
    return ((x % span) * np.uint32((1 << 32) % span) + y % span) % span


def check(ok, where):
    if not ok:
        raise ValueError(f"日志或随机数校验失败：{where}")


def demo_lengths(q_rows, counts, n_demo, stride):
    # 每条成功示范只有一个 Q 起点能完整执行 stride 步，且终步得到奖励。
    # 该起点等于示范右开边界减 stride。先排除单列抽中次数超过正例总数的起点。
    # 若剩余候选在某行的总次数恰好等于该行正例数，则该行所有命中候选都是正例。
    matrix = np.array(q_rows)
    y = np.array(counts)
    candidate = np.flatnonzero(np.all(matrix <= y[:, None], axis=0))
    reduced = matrix[:, candidate]
    forced = (reduced[reduced.sum(axis=1) == y].sum(axis=0) > 0)
    starts = candidate[forced]
    check(len(starts) == n_demo, "无法由逐次正例计数唯一确定全部示范边界")
    check(np.array_equal(matrix[:, starts].sum(axis=1), y), "示范 Q 正例")
    lengths = np.diff(np.r_[0, starts + stride])
    check(lengths.min() >= stride and lengths.sum() == matrix.shape[1], "示范总步数")
    return lengths.tolist(), len(candidate)


def exposure(ids, all_ids, ends, demo_n, episodes, horizon, stride):
    # 在线按 episodes.jsonl 顺序编号。示范按插入顺序编号。两类真实步编号均为零基。
    detail = {}
    cut = ends[demo_n - 1]
    for name, mask, offset in (("示范", ids < cut, 0), ("在线", ids >= cut, demo_n)):
        x = ids[mask]
        unique, freq = np.unique(x, return_counts=True)
        ep = np.searchsorted(ends, x, side="right")
        available = ends[ep] - x
        pad = np.maximum(0, horizon - available)
        n = len(x)
        counts = Counter((ep - offset + 1).tolist())
        stat = {
            "抽取数": n,
            "段内不同起点": len(unique),
            "段内重复抽取": n - len(unique),
            "段内重复比例": (n - len(unique)) / n if n else None,
            "此前已抽过的起点本段抽取数": int(np.isin(x, all_ids).sum()),
            "单起点最高抽中次数": int(freq.max(initial=0)),
            "起点按抽中次数计数": dict(sorted(Counter(freq.tolist()).items())),
            "含尾填充的窗口": int((pad > 0).sum()),
            "前五步含填充的窗口": int((available < stride).sum()),
            "填充动作槽数": int(pad.sum()),
            "填充动作槽比例": int(pad.sum()) / (n * horizon) if n else None,
            "各轨迹抽取数_从1计": dict(sorted(counts.items())),
        }
        if name == "在线" and n:
            by_init = Counter(episodes[j - 1]["init_id"] for j in counts for _ in range(counts[j]))
            stat.update({
                "初态抽取数": dict(sorted(by_init.items())),
                "初态前三占比": sum(v for _, v in by_init.most_common(3)) / n,
                "按抽取份额折算的有效初态数": n ** 2 / sum(v ** 2 for v in by_init.values()),
                "按抽取份额折算的有效轨迹数": n ** 2 / sum(v ** 2 for v in counts.values()),
                "前十局成功轨迹抽取数": sum(v for j, v in counts.items() if j <= 10),
                "前十局成功轨迹占比": sum(v for j, v in counts.items() if j <= 10) / n,
                "抽中轨迹按窗口加权平均步数": sum(v * episodes[j - 1]["steps"] for j, v in counts.items()) / n,
                "重规划起点抽取数": int(((np.array([episodes[j - 1]["steps"] for j in ep - offset + 1]) - available) % stride == 0).sum()),
            })
        detail[name] = stat
    return detail


@np.errstate(over="ignore")
def reconstruct(episodes, hosts, horizon):
    # 仅针对无循环覆盖、离线占比零且按完整回合更新的单任务。随机流为 JAX
    # threefry_partitionable=True、默认 int32。先抽价值批，再从成功步中抽 BC。
    config = hosts[max(hosts)]["settings"]
    stride, batch, utd, seed = (config[k] for k in ("replan", "batch", "utd", "seed"))
    check(config['offline_ratio'] == 0 and config['timeout_target'] == 'terminal_zero'
          and config['experiment_version'] == 4 and len(config['tasks']) == 1
          and config['td_candidate_mode'] == 'filtered_seed', "协议不匹配")
    check(horizon == 10 and stride == 5, "动作窗长或重规划步数")
    demo_size = episodes[0]["demo_bc_eligible_starts"]
    total = demo_size + episodes[-1]["step"]
    is_success = np.zeros(total, dtype=bool)
    is_success[:demo_size] = True
    # 第一个位置是完整 5 步正例或超时终止窗，其余 4 个不足 5 步，不进入 Q 损失。
    terminals = np.zeros(total, dtype=np.int8)
    key, combine = (0, seed or 42), (0, seed + 100)
    checks, positions, q_rows, demo_pos, invalid_demo = [], [], [], [], []
    drawn = Counter()
    t = 0
    for episode, row in enumerate(episodes, 1):
        t += row["steps"]
        check(row["step"] == t and row["steps"] >= stride and row["complete"]
              and row["completed_episodes"] == episode, f"第 {episode} 局回合边界")
        stop = demo_size + t
        is_success[stop-row["steps"]:stop] = row["success"]
        terminals[stop-stride:stop] = -1
        terminals[stop-stride] = 1 if row["success"] else 2
        upper = stop - stride
        eligible = np.flatnonzero(is_success[:upper])
        check(row["demo_bc_eligible_starts"] == demo_size and
              row["online_bc_eligible_starts"] == len(eligible) - demo_size, f"第 {episode} 局可抽起点")
        for u in row["outer_updates"]:
            i = len(positions) + 1
            check(u["update"] == i, f"第 {i} 次更新顺序")
            qkey, key = split(key)
            bkey, key = split(key)
            combine, _ = split(combine)
            q = randint(qkey, batch * utd, upper)
            b = eligible[randint(bkey, batch, len(eligible))]
            positions.append(b)
            demo_bc = int((b < demo_size).sum())
            for label, value in (
                ("demo_bc_draws", demo_bc), ("online_bc_draws", batch - demo_bc),
                ("online_positive_q_draws", int((terminals[q] == 1).sum())),
                ("online_zero_terminal_q_draws", int((terminals[q] == 2).sum())),
            ):
                check(u[label] == value, f"第 {i} 次 {label}")
                drawn[label] += value
            drawn["demo_positive_q_draws"] += u["demo_positive_q_draws"]
            q_rows.append(np.bincount(q, minlength=demo_size)[:demo_size].astype(np.int16))
            demo_pos.append(u["demo_positive_q_draws"])
            invalid_demo.append(batch * utd - u["filter_valid_rows"] - int(np.count_nonzero(terminals[q])))
        check(len(positions) == row["updates"] and len(positions)*batch == row["used_main_windows"],
              f"第 {episode} 局累计更新")
        if t in hosts:
            host = hosts[t]
            check(host["updates"] == len(positions) and host["draw_counts"] == dict(drawn),
                  f"第 {t} 步累计计数")
            check(host["replay_rngs"]["replay_buffer"] == list(key) and host["combine_rng"] == list(combine),
                  f"第 {t} 步随机数状态")
            checks.append({"步数": t, "更新": len(positions), "回放随机数": key, "组批随机数": combine})
    check(len(checks) == len(hosts) and t == max(hosts), "检查点与逐局日志范围")
    lengths, candidates = demo_lengths(q_rows, demo_pos, config["num_data"], stride)
    # 另用未参与求解的 filter_valid_rows 验证全部示范末尾五步的覆盖。
    ends = np.cumsum(lengths + [e["steps"] for e in episodes])
    d_tail = (ends[:len(lengths), None] - np.arange(1, stride + 1)).ravel()
    check(np.array_equal(np.array(q_rows)[:, d_tail].sum(axis=1), invalid_demo), "逐次有效筛选行数")
    pos = np.asarray(positions)
    last = len(pos)
    spans = [(1, last), (1, 130), (1, 264), (131, 264), (265, last)]
    if len(episodes) > 20:
        spans.append((episodes[-21]["updates"] + 1, last))
    summaries = {}
    for start, stop in spans:
        if 1 <= start <= stop <= last:
            summaries[f"{start}–{stop}"] = exposure(pos[start-1:stop].ravel(), pos[:start-1].ravel(),
                                                   ends, len(lengths), episodes, horizon, stride)
    return {
        "口径": "重建值，并非直接记录。回放起点为零基全池行号，每行对应一次外层更新。"
                "示范排在前面，在线步骤从示范总步数起，含失败局占用的行。"
                "同一起点可使用不同图像增强和噪声。分段按更新次数从 1 计，含两端。"
                "填充指 10 步窗超出本局后重复最后一次动作。有效数为份额平方和倒数。",
        "校验": {"逐局更新和可抽起点": len(episodes), "逐次BC与Q计数及筛选行数": last,
                 "检查点": checks, "示范正例候选数": candidates, "确定的示范数": len(lengths)},
        "示范长度": lengths, "示范总步数": demo_size, "分段": summaries, "回放起点": pos.tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="内含 episodes.jsonl 及末次 host-步数.json 的原始运行目录")
    parser.add_argument("--host", type=Path, action="append", default=[], help="补充任意中间检查点的宿主状态 JSON")
    parser.add_argument("--out", type=Path, help="新建 JSON 路径，省略时输出到终端")
    args = parser.parse_args()
    episodes = [json.loads(l) for l in (args.run/"episodes.jsonl").read_text(encoding="utf8").splitlines() if l.strip()]
    hosts = {}
    for p in [*sorted(args.run.glob("host-*.json")), *args.host]:
        h = json.loads(p.read_text(encoding="utf8"))
        if h["updates"]:
            check(h["step"] not in hosts or h == hosts[h["step"]], f"重复检查点 {p.name}")
            hosts[h["step"]] = h
    check(bool(hosts), "缺少带随机数状态的检查点")
    result = json.dumps(reconstruct(episodes, hosts, 10), ensure_ascii=False, allow_nan=False)
    if args.out:
        with args.out.open("x", encoding="utf8") as f:
            print(result, file=f)
    else:
        print(result)


if __name__ == "__main__":
    main()
