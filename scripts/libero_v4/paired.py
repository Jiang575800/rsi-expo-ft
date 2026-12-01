"""根据相同留出初态的两组终测计算成功率区间与精确配对检验。"""
import json
from math import comb, sqrt
from statistics import NormalDist

from scripts.libero_v3.run import json_once, sha256


def wilson(successes, n):
    z = NormalDist().inv_cdf(0.975)
    p = successes / n
    denom = 1 + z ** 2 / n
    center = (p + z ** 2 / (2 * n)) / denom
    half = z / denom * sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2))
    return [max(0., center - half), min(1., center + half)]


def record_paired_result(output, task):
    outcomes = {}
    arms = {}
    for arm in ("baseline", "both"):
        receipt = output / f"{arm}.complete.json"
        if not receipt.is_file():
            return
        path = output / "runs" / arm / "evaluation.json"
        if json.loads(receipt.read_text())["evaluation_sha256"] != sha256(path):
            raise ValueError(f"终测结果与 {arm} 回执不符")
        data = json.loads(path.read_text())
        if data["split"] != "test" or data["sft_only"] or data["teacher_calls"] != 0:
            raise ValueError(f"{arm} 的评估口径不符")
        trials = data["tasks"][task["id"]]["trials"]
        ids = task["test_init_ids"]
        if ([r["init_id"] for r in trials] != ids or
                any(type(r["success"]) is not bool or r["command"] != task["main_command"] for r in trials)):
            raise ValueError(f"{arm} 的逐局记录与锁定的留出初态或命令不符")
        values = [r["success"] for r in trials]
        outcomes[arm] = values
        arms[arm] = dict(successes=sum(values), episodes=len(values), success_rate=sum(values)/len(values),
                         wilson_95=wilson(sum(values), len(values)))
    paired = list(zip(outcomes["baseline"], outcomes["both"], strict=True))
    baseline_only = sum(a and not b for a, b in paired)
    both_only = sum(b and not a for a, b in paired)
    n = baseline_only + both_only
    tail = sum(comb(n, i) for i in range(min(baseline_only, both_only) + 1))
    json_once(output / "paired-evaluation.json",
              dict(task=task["id"], arms=arms, baseline_only=baseline_only, both_only=both_only,
                   difference_both_minus_baseline=(both_only - baseline_only) / len(paired),
                   mcnemar_exact_two_sided_p=min(1., 2 * tail / 2 ** n)))
