"""第 60 号任务的固定对象身份、执行前条件与模拟器证据。"""

import numpy as np


GUARD = "libero90_left_bowl_v2"
MAIN = "pick up the black bowl on the left and put it in the tray"
PICK = "PICK_LEFT_BOWL"
PLACE = "PLACE_LEFT_BOWL"
COMMANDS = {
    PICK: "Pick up the black bowl that was on the left at the start.",
    PLACE: "Place the black bowl that was on the left at the start in the tray.",
}
TARGET = "akita_black_bowl_1"
DISTRACTOR = "akita_black_bowl_2"
TRAY = "wooden_tray_1_contain_region"
LIFT_M = 0.02
APPROACH_M = 0.12
STABLE_STEPS = 3
RELEASE_STEPS = 5


def check_menu(main, menu):
    if main != MAIN or menu != {"MAIN": MAIN, **COMMANDS}:
        raise ValueError("第 60 号任务的子指令缺少正确阶段、初始左碗身份或目的地")


class LeftBowlGuard:
    """特权信息仅在主机上核验，策略与 API 只接收原有观测。"""

    def __init__(self, env):
        if env.suite != "libero_90" or env.task_id != 60 or env.main_command != MAIN:
            raise ValueError("左碗校验器与原版 LIBERO 的任务身份不符")
        self.domain = env._sim.env
        goals = [[str(v).lower() for v in p] for p in self.domain.parsed_problem["goal_state"]]
        if goals != [["in", TARGET, TRAY]]:
            raise ValueError(f"第 60 号任务的 BDDL 目标发生变化：{goals}")
        self.initial = {name: self.position(name).copy() for name in (TARGET, DISTRACTOR)}
        self.frames = []
        self.rejections = {}
        self.vetoes = []

    def position(self, name):
        pos = np.asarray(self.domain.sim.data.body_xpos[self.domain.obj_body_id[name]], dtype=float)
        if pos.shape != (3,) or not np.isfinite(pos).all():
            raise ValueError(f"缺少物理对象的位置：{name}")
        return pos

    def observe(self, obs, *, success=False):
        domain = self.domain
        fingers = domain.robots[0].gripper
        obj = domain.objects_dict[TARGET]
        bilateral = all(domain.check_contact(fingers.important_geoms[side], obj)
                        for side in ("left_finger", "right_finger"))
        target = self.position(TARGET)
        other = self.position(DISTRACTOR)
        # 原任务谓词也用于第二只碗。以固定物体 ID 定义身份，不随相机或当前位置变化。
        inside = bool(domain._eval_predicate(["in", TARGET, TRAY]))
        other_inside = bool(domain._eval_predicate(["in", DISTRACTOR, TRAY]))
        if inside != bool(success):
            raise ValueError("左碗入盘谓词与原版 LIBERO 的终局奖励不一致")
        right_contact = bool(domain.check_contact(fingers, domain.objects_dict[DISTRACTOR]))
        other_displacement = float(np.linalg.norm(other - self.initial[DISTRACTOR]))
        height = float(target[2] - self.initial[TARGET][2])
        distance = float(np.linalg.norm(target - obs["state"][:3]))
        if not np.isfinite(distance):
            raise ValueError("末端至目标碗距离无效")
        self.frames.append(dict(held=bool(bilateral and height >= LIFT_M), near=distance <= APPROACH_M,
                                inside=inside, target_contact=bool(bilateral), height_m=height,
                                hand_distance_m=distance, other_contact=right_contact,
                                other_in=other_inside, other_displacement_m=other_displacement))
        step = len(self.frames) - 1
        for reason, wrong in (("right_contact", right_contact), ("right_moved", other_displacement >= LIFT_M),
                              ("right_in_tray", other_inside)):
            if wrong:
                self.rejections.setdefault(reason, step)

    def command(self, proposed):
        if proposed not in {"MAIN", PICK, PLACE}:
            raise ValueError("选令超出经过核验的菜单")
        if proposed == "MAIN":
            return proposed
        stage = self.frames[-1]
        if self.rejections or (proposed == PICK and stage["held"]) or (proposed == PLACE and not stage["held"]):
            self.vetoes.append(dict(step=len(self.frames)-1, proposed=proposed, applied="MAIN"))
            return "MAIN"
        return proposed

    def verdict(self, complete):
        reasons = dict(self.rejections)
        if not complete:
            reasons["partial_episode"] = len(self.frames) - 1
        return dict(guard=GUARD, accepted=not reasons, reasons=reasons, vetoes=self.vetoes,
                    intervals=physical_intervals(self.frames) if not reasons else [])


def physical_intervals(frames):
    """以控制步而非下采样帧标注。只收录贴近左碗的抓取，以及有持碗证据直至成功的搬运。"""
    if any(f["other_contact"] or f["other_in"] or f["other_displacement_m"] >= LIFT_M for f in frames):
        return []
    events = []
    held_count = 0
    last_held = carry_start = None
    near_start = 0
    for step, frame in enumerate(frames):
        if not frame["near"]:
            near_start = step + 1
        if frame["held"]:
            held_count += 1
            if held_count == STABLE_STEPS and carry_start is None:
                acquired = step - STABLE_STEPS + 1
                # 只保留最接近完成拿起的一个选令周期，避免长期空转进入抓取监督。
                start = max(near_start, acquired - 25)
                if start < step:
                    events.append(dict(subtask_id=PICK, start=start, end=step))
                carry_start = step
            last_held = step
        else:
            held_count = 0
            if last_held is None or step - last_held > RELEASE_STEPS:
                carry_start = None
        if frame["inside"] and carry_start is not None and carry_start < step:
            events.append(dict(subtask_id=PLACE, start=carry_start, end=step))
            break
    return events
