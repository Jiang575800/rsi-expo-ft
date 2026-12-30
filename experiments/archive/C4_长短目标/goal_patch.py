"""保持两个阶段的物理判据和 BDDL 不变，仅短任务在首次入屉结束。"""
from pathlib import Path
from hashlib import sha256
import sys

def patch(root):
    path=Path(root).resolve()/'expo_ft/env/libero_pro_adapter.py'
    assert path.resolve()==path and 'raw' not in path.parts and 'rsi-next-task5-prep-1210' not in path.parts
    src=path.read_text()
    edits=[
    ('        self._convention = macros.IMAGE_CONVENTION', '''        self._short_goal = False
        import os
        if os.environ.get("RSI_GOAL"):
            short = "put the chocolate pudding in the top drawer of the cabinet"
            menu = {"5S": short, "5L": short + " and close it"}
            if (self.suite, self.task_id, self.main_command) != ("libero_90", 5, menu["5L"]):
                raise ValueError("原始任务与任务 5 不符")
            self.main_command = menu[os.environ["RSI_GOAL"]]
            if task_config.main_command != self.main_command:
                raise ValueError("目标与任务清单不一致")
            predicates = {p[0]: p for p in self._sim.env.parsed_problem["goal_state"]}
            if predicates != {"in": ["in", "chocolate_pudding_1", "wooden_cabinet_1_top_region"],
                               "close": ["close", "wooden_cabinet_1_top_region"]}:
                raise ValueError(f"任务 5 谓词不符 {predicates}")
            self._short_goal = self.main_command == short
            self._in_goal = predicates["in"]
        self._convention = macros.IMAGE_CONVENTION'''),
    ('    def reset(self, init_id=None):','''    def _goal_success(self, success):
        return bool(self._sim.env._eval_predicate(self._in_goal)) if self._short_goal else bool(success)

    def reset(self, init_id=None):'''),
    ('if self._sim.check_success():','if self._goal_success(self._sim.check_success()):'),
    ('terminated = bool(success)','terminated = self._goal_success(success)')]
    expected='05b383b7f534cc761ed7bc31e737ef454ac4eb9386a01973f3688f864d5f155d'
    if sha256(src.encode()).hexdigest()!=expected:
        for before,after in reversed(edits):
            assert src.count(after)==1
            src=src.replace(after,before)
    assert sha256(src.encode()).hexdigest()==expected
    for before,after in edits:
        assert src.count(before)==1
        src=src.replace(before,after)
    compile(src,str(path),'exec')
    if path.read_text()!=src:
        path.with_suffix(".new").write_text(src)
        path.with_suffix(".new").replace(path)
    print(sha256(path.read_bytes()).hexdigest(),path)

if __name__=='__main__':
    patch(sys.argv[1])
