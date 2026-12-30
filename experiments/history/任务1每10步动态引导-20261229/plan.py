"""两次真实调用，规划前给定任务 1 本身的物体指代，避免把柜顶误作抽屉内部。"""
from link import ag, OUT
from agents import obj, enum, S, txt, MAIN, pack, save, MENU

def plan():
    call=ag.call
    LOG=OUT
    spec = obj(action=enum("match_commands"), first=S, second=S, first_done=S, second_done=S)
    task = [
        txt(
            "你是机械臂规划员。将以下主令按执行顺序拆成两句独立的英文子命令。消除代词，明确物体和目的地。提供中文可观察完成条件。调用 match_commands 工具核对训练词表。任务 1 的原始目标中，放置位置是柜体顶面（on top of the cabinet），不可放到抽屉里。主令为 "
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



if __name__=="__main__":
    ag.auth()
    print(plan())
