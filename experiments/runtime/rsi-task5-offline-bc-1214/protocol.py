"""固定回放索引及实验口径。"""

DEMO_ROWS = 5399
ORIGINAL_STEPS = 12353
CHECKS = (0, 32, 64, 130, 264)
BATCH_SIZE = 65

def load_draws(data):
    a, b, c = (data[key] for key in ("仅示范A", "原样B", "局部替换C"))
    for batches in (a, b, c):
        if len(batches) != CHECKS[-1]:
            raise ValueError("回放更新次数错误")
        for batch in batches:
            if len(batch) != BATCH_SIZE or any(type(i) is not int or not 0 <= i < DEMO_ROWS + ORIGINAL_STEPS - 5 for i in batch):
                raise ValueError("回放起点或批量错误")

    changed_a = 0
    replacements = []
    for update, (left, original, right) in enumerate(zip(a, b, c, strict=True), 1):
        for column, (expert, current, replacement) in enumerate(zip(left, original, right, strict=True)):
            if expert >= DEMO_ROWS or (current < DEMO_ROWS and expert != current):
                raise ValueError("A 必须只替换在线窗口")
            changed_a += int(expert != current)
            if current != replacement:
                if min(current, replacement) < DEMO_ROWS:
                    raise ValueError("C 必须保留 B 中的示范窗口")
                replacements.append([update, column, current, replacement])
    if changed_a != 5372 or len(replacements) != 199 or replacements != data["变更明细"] or data["未匹配"]:
        raise ValueError("固定回放清单与核查结果不符")
    return {"A": a, "B": b, "C": c, "D": b}
