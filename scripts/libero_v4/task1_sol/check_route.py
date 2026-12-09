"""在历史画面上检查两个动作块，只有显式指定 --live 才请求教师。"""

import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
from expo_ft.libero_driver import collect_episode
from expo_ft.subtasks.budget import Budget
from expo_ft.subtasks.teacher import ASTRA_62_MODEL, DECISION_MODEL, Teacher, _panel

from replay_inputs import main, menu, obs, root

live = "--live" in sys.argv
with tempfile.TemporaryDirectory() as temp:
    d = root / "sol-check" if live else Path(temp)
    if not live:
        os.environ["RSI_TEACHER_BUDGET"] = str(d / "budget.jsonl")
        Budget.initialize_v4(d / "budget.jsonl")
        os.environ["RSI_TEACHER_API_KEY"] = "test"
    else:
        os.environ["RSI_TEACHER_API_KEY"] = sys.stdin.readline().strip()
    calls = []
    t = Teacher(d, v4_menu=True, v3_horizon=10, model=ASTRA_62_MODEL, transport="platform_proxy")
    assert t.model == ASTRA_62_MODEL
    orig = t._post_json

    def post(endpoint, key, p):
        assert (
            endpoint == "https://api.openai.com/v1/responses"
            and p["model"] == DECISION_MODEL
            and p["reasoning"] == {"effort": "low"}
        )
        assert p["text"]["format"]["schema"]["properties"]["subtask_id"]["enum"] == ["CLOSE", "PUT"]
        instructions, query, panel = p["input"][0]["content"]
        ctx = json.loads(query["text"])
        step = ctx["step"]
        assert panel == _panel(obs(step)) and ctx["robot_state"] == obs(step)["state"].tolist()
        assert ctx["completion_conditions"] == menu.guidance["completion_conditions"]
        calls.append([step, ctx["previous_id"]])
        if live:
            return orig(endpoint, key, p)
        out = {"subtask_id": "CLOSE" if not step else "PUT"}
        return dict(
            model=DECISION_MODEL,
            service_tier="default",
            status="completed",
            usage=dict(input_tokens=1000, output_tokens=21),
            output=[dict(type="message", content=[dict(type="output_text", text=json.dumps(out))])],
        )

    t._post_json = post
    if not live:
        t._proxy.prepare = lambda: None

    class Env:
        main_command = main

        def reset(self):
            self.i = 0
            return obs(0)

        def step(self, act):
            self.i += 1
            return obs(5 if self.i >= 5 else 0), 0, False, self.i == 10

    seen = []

    def sample(o):
        seen.append(o["prompt"])
        return np.zeros((5, 7))

    res = collect_episode(
        Env(),
        sample,
        5,
        10,
        "task1-sol-check",
        lambda x: None,
        menu=menu,
        decide=t.decision,
        decision_interval_blocks=1,
        decide_on_reset=True,
    )
    t.close()
    assert seen == [menu[x["id"]] for x in res["decisions"]]
    if not live:
        assert seen == [menu["CLOSE"], menu["PUT"]] and calls == [[0, None], [5, "CLOSE"]]
        assert t.budget.status()["spent_microusd"] == 4420
    print("实测" if live else "模拟", calls, seen, t.budget.status())
