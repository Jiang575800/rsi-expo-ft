"""只给独立代码副本安装任务 5 的 F/E/M 学习器对照。源文件摘要固定，重复应用不改文件。"""
import argparse
from hashlib import sha256
import os
from pathlib import Path
import stat
import tempfile

ALG = "expo_ft/agents/alg/expo_ft.py"
PROC = "expo_ft/data/batch_processor.py"
BUF = "expo_ft/data/replay_buffer.py"
ORIGINAL = {
    ALG: "edccbe8d3fa456095dfe56880e98d120ef6db79a4afa2a650465149f17c71b6f",
    PROC: "de37dee8b4c9afb867dc7dad527da621a7c7b9eaf20f03ec47a65e63da933dbd",
    BUF: "90e9c21682e7daea69c737685c55699ffbe285d65c4a4aad94d87a9879bd2a78",
}

# 不改 JIT 参数、优化器或更新顺序。旧版冻结分支已模拟增强和 VLA 的两次随机键拆分。
EDITS = {
    ALG: [
        ('        if not np.isfinite(lambda_sub) or lambda_sub < 0:\n', '''        import os
        arm = os.environ.get("RSI_ARM")
        if arm not in ("F", "E", "M") or freeze_vla != (arm == "F"):
            raise ValueError("RSI_ARM 与 freeze_vla 不一致")
        if not self.actor_success_only or self.n_edit_samples <= 0 or actor_batch is None:
            raise ValueError("三组均须提供成功轨迹批次并开启编辑器")
        if sub_actor_batch is not None or lambda_sub != 0:
            raise ValueError("本轮禁用辅助 BC")
        if not np.isfinite(lambda_sub) or lambda_sub < 0:
'''),
        ('''            if not freeze_vla:
                agent, temperature_info = agent.update_temperature(editor_info["entropy"])
                actor_info = {**actor_info, **temperature_info}
''', '''            agent, temperature_info = agent.update_temperature(editor_info["entropy"])
            actor_info = {**actor_info, **temperature_info}
'''),
    ],
    PROC: [
        ('        self.replay_buffer = replay_buffer\n', '''        self.replay_buffer = replay_buffer
        self._rsi_queue_size = queue_size
'''),
        ('        if self.use_dagger_hil_sampling or self.offline_ratio == 0:\n', '''        import os
        arm = os.environ.get("RSI_ARM")
        if arm not in ("F", "E", "M") or getattr(self, "_rsi_arm", arm) != arm:
            raise ValueError("RSI_ARM 缺失或中途发生变化")
        if (self.use_dagger_hil_sampling or self.offline_ratio != 0 or
                not self.actor_success_only or self._rsi_queue_size != 1):
            raise ValueError("本轮要求单个混合回放池、仅成功轨迹 BC、queue_size=1")
        self._rsi_arm = arm
        self.replay_buffer.rsi_bc_trace = None
        if self.use_dagger_hil_sampling or self.offline_ratio == 0:
'''),
        ('        return batch, actor_batch, new_rng\n', '''        trace = self.replay_buffer.rsi_bc_trace
        if (actor_batch is None or not trace or trace["arm"] != arm or
                len(trace["indices"]) != self.batch_size):
            raise RuntimeError("缺少本轮 BC 抽样或审计不完整")
        return batch, actor_batch, new_rng
'''),
    ],
    BUF: [
        ('            if len(eligible_indices) == 0:\n', '''            if success_only:
                arm = os.environ.get("RSI_ARM")
                if arm not in ("F", "E", "M") or hil_only:
                    raise ValueError("无效 BC 分组或 HIL 抽样")
                cut = self._v4_demo_count
                if cut is None or not (0 < cut <= len(self) < self._capacity):
                    raise ValueError("示范边界无效或回放池已满")
                if not self.dataset_dict["dones"][cut - 1]:
                    raise ValueError("示范区间未在回合结束处分隔")
                # 只限制 E 的 BC 候选集，保持 Q 的池子和三组随机键推进方式。
                if arm == "E":
                    eligible_indices = eligible_indices[eligible_indices < cut]
            if len(eligible_indices) == 0:
'''),
        ('            self.v4_draw_counts["online_bc_draws"] = int((~demo).sum())\n', '''            self.v4_draw_counts["online_bc_draws"] = int((~demo).sum())
            arm = os.environ["RSI_ARM"]
            if arm == "E" and not demo.all():
                raise RuntimeError("E 组混入在线 BC")
            used = arm != "F"
            for source in ("demo", "online"):
                self.v4_draw_counts[source + "_bc_used"] = (
                    self.v4_draw_counts[source + "_bc_draws"] if used else 0
                )
            # 序号与回放行均从零开始。末尾的重复动作槽按原始动作窗口长度统计。
            rows = np.asarray(indices)
            ends = np.flatnonzero(self.dataset_dict["dones"][:len(self)])
            episodes = np.searchsorted(ends, rows)
            if np.any(episodes >= len(ends)) or not self.dataset_dict["is_success"][rows].all():
                raise RuntimeError("BC 样本来自未完结或未标记成功的回合")
            self.rsi_bc_trace = dict(
                arm=arm, applied=used, demo_count=int(self._v4_demo_count),
                demo_episodes=int((ends < self._v4_demo_count).sum()),
                indices=rows.tolist(), episodes=episodes.tolist(),
                padded_slots=np.maximum(0, rows + self._action_horizon - 1 - ends[episodes]).tolist(),
            )
'''),
    ],
}


def transform(name, data):
    """反向还原后校验摘要，确保只接受准确的原版或本版产物。"""
    src = data.decode()
    if sha256(data).hexdigest() != ORIGINAL[name]:
        for old, new in reversed(EDITS[name]):
            if src.count(new) != 1:
                raise ValueError(f"{name} 与指定的原版及本版均不符")
            src = src.replace(new, old)
        if sha256(src.encode()).hexdigest() != ORIGINAL[name]:
            raise ValueError(f"{name} 存在未识别改动")
    for old, new in EDITS[name]:
        if src.count(old) != 1:
            raise ValueError(f"{name} 补丁定位失败")
        src = src.replace(old, new)
    compile(src, name, "exec")
    return src.encode()


def install(root, check=False):
    root = Path(root).resolve(strict=True)
    if "raw" in root.parts or "rsi-next-task5-prep-1210" in root.parts:
        raise ValueError("禁止修改证据或历史目录")
    plans = {}
    for name in ORIGINAL:
        path = root / name
        if path.resolve(strict=True) != path or not path.is_file():
            raise ValueError(f"不接受链接或非普通文件 {path}")
        before = path.read_bytes()
        after = transform(name, before)
        plans[path] = before, after
    for path, (before, after) in plans.items():
        if before != after:
            if check:
                raise ValueError(f"{path} 尚未应用补丁")
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
                tmp.write(after)
            try:
                os.chmod(tmp.name, stat.S_IMODE(path.stat().st_mode))
                if path.read_bytes() != before:
                    raise RuntimeError(f"{path} 被并发修改")
                os.replace(tmp.name, path)
            finally:
                Path(tmp.name).unlink(missing_ok=True)
        if path.read_bytes() != after:
            raise RuntimeError(f"{path} 回读校验失败")
        print(sha256(after).hexdigest(), path.relative_to(root))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root")
    parser.add_argument("--check", action="store_true", help="仅校验已安装的补丁")
    args = parser.parse_args()
    install(args.root, args.check)
