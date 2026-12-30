"""只决定何时询问。具体命令由每份真实教师回执指定，直到下一份回执才可能改变。"""

INTERVAL = 10
MENU_IDS = ("MAIN", "CLOSE", "PUT")


def due(training, t):
    return training and t > 0 and t % INTERVAL == 0


def next_command(training, t, current, decide, log):
    assert current in MENU_IDS and t >= 0 and t % 5 == 0
    if not training:
        assert current == "MAIN" and not log
        return "MAIN"
    if not due(training, t):
        return current
    a = decide(t, current)
    if not (a["t"] == t and a["active"] == current and a["choice"] in MENU_IDS
            and len(a["threads"]) == 1 and a["threads"][0]):
        raise ValueError("本轮选令缺少匹配的正式回执")
    log.append(a)
    return a["choice"]


def check_episode(d):
    train = d["mode"] == "train"
    ticks = list(range(INTERVAL, d["n"], INTERVAL)) if train else []
    assert [v["t"] for v in d["decisions"]] == ticks
    assert len(d["rows"]) == d["n"]
    assert [b["t"] for b in d["blocks"]] == list(range(0, d["n"], 5))
    current = "MAIN"
    decisions = iter(d["decisions"])
    seen = []
    for b in d["blocks"]:
        t = b["t"]
        current = next_command(train, t, current, lambda *_: next(decisions), seen)
        assert b["cmd"] == current
        assert all(r["cmd"] == current for r in d["rows"][t:t + 5])
    assert seen == d["decisions"]
    return [a for a in seen if a["active"] != a["choice"]]
