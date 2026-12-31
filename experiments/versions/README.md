# 旧编号与当前版本对照

[返回三条路线](../../README.md)　[版本维护](../../docs/版本维护.md)　[历史清单](index.json)　[当前版本](releases.json)

仓库使用 [V4](https://github.com/Jiang575800/rsi-expo-ft/tree/v4-base) 和[八个研究版本](https://github.com/Jiang575800/rsi-expo-ft/releases)。[C0 五任务复现](../C_expo_base/C0_libero5/README.md) 沿用 LIBERO-90 的任务号，不占旧实验流水号。下表保留旧编号、配置和入口，点击研究版本即可下载。旧 C1、C2、C3 分别归入 [C1 微调](../C_expo_base/C1_vla/README.md)的 C1.1、C1.2、C1.3。[C1.4](../C_expo_base/C1_vla/C1.4_weighting/README.md) 和 [C2 在线价值学习](../C_expo_base/C2_online_critic/README.md) 是补充实验，不占旧号。B1 检验重标注效果，B2 仅记录全链路联调。

旧 24 和 30 分别保存在主分支的归档区和工具区。旧 10、11 只用作构建依赖。需要核对升级前的两份绘图脚本时，可以查阅[整理前的任务 5 代码](https://github.com/Jiang575800/rsi-expo-ft/tree/6e0cf0e84fa10be767e02a3bd59e029af4671664/experiments/history/任务5三卡续训300局-20261230)。

| 旧号 | 旧记录 | 现在的位置 | 下载 |
| --- | --- | --- | --- |
| 01 | [停滞现场复判](t1-review.md) | [A1](../A_online_guidance/A1_guidance_effect/README.md) | [A1-v1.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/A1-v1.0) |
| 02 | [单卡稀疏语言引导](t1-guide.md) | [A2](../A_online_guidance/A2_visual_teacher/README.md) | [A2-v1.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/A2-v1.0) |
| 03 | [关屉后的介入时机](t1-timing.md) | [A1](../A_online_guidance/A1_guidance_effect/README.md) | [A1-v1.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/A1-v1.0) |
| 04 | [阶段切换的跨任务检验](t1-stage.md) | [A1](../A_online_guidance/A1_guidance_effect/README.md) | [A1-v1.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/A1-v1.0) |
| 05 | [事后语言重标注先导](t1-hindsight.md) | [B1](../B_language_relabel/B1_fixed_replay/README.md) | [B1-v1.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/B1-v1.0) |
| 06 | [事后重标注扩样](t1-scale.md) | [B1](../B_language_relabel/B1_fixed_replay/README.md) | [B1-v1.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/B1-v1.0) |
| 07 | [逐次视觉判断关屉](t1-drawer.md) | [A2](../A_online_guidance/A2_visual_teacher/README.md) | [A2-v1.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/A2-v1.0) |
| 08 | [三阶段智能体与离线微调](t1-agent.md) | [B2](../B_language_relabel/B2_online_pipeline/README.md) 离线试跑 | [B2-v1.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/B2-v1.0) |
| 09 | [单卡三阶段在线强化学习](t1-online.md) | [B2](../B_language_relabel/B2_online_pipeline/README.md) 在线试跑 | [B2-v1.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/B2-v1.0) |
| 10 | [三卡准备](t1-three.md) | [构建依赖](../shared/README.md) | — |
| 11 | [动态选令](t1-dynamic.md) | [构建依赖](../shared/README.md) | — |
| 12 | [在线教师与事后监督的联调](t1-teacher.md) | [B2](../B_language_relabel/B2_online_pipeline/README.md) 全链路联调 | [B2-v1.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/B2-v1.0) |
| 13 | [成功轨迹的 Q 引导动作重标](t1-q.md) | [C1.3](../C_expo_base/C1_vla/C1.3_q_relabel/README.md) 更换动作标签 | [C1-v2.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/C1-v2.0) |
| 14 | [种子 621 同机初评](t1-baseline.md) | [B2](../B_language_relabel/B2_online_pipeline/README.md) 同机初评 | [B2-v1.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/B2-v1.0) |
| 15 | [组件交叉诊断](t1-swap.md) | [B2](../B_language_relabel/B2_online_pipeline/README.md) 附录诊断 | [B2-v1.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/B2-v1.0) |
| 16 | [双关基线与冻结策略对照审计](t5-audit.md) | [C1.1](../C_expo_base/C1_vla/C1.1_replay_bc/README.md) 数据审计 | [C1-v2.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/C1-v2.0) |
| 17 | [固定回放的四组离线行为克隆](t5-bc.md) | [C1.1](../C_expo_base/C1_vla/C1.1_replay_bc/README.md) | [C1-v2.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/C1-v2.0) |
| 18 | [成功轨迹的分段动作质量](t5-quality.md) | [C1.2](../C_expo_base/C1_vla/C1.2_action_quality/README.md) | [C1-v2.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/C1-v2.0) |
| 19 | [单块五步跳过复演](t5-skip.md) | [C1.2](../C_expo_base/C1_vla/C1.2_action_quality/README.md) | [C1-v2.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/C1-v2.0) |
| 20 | [同状态五步闭环分支](t5-branch.md) | [C1.2](../C_expo_base/C1_vla/C1.2_action_quality/README.md) | [C1-v2.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/C1-v2.0) |
| 21 | [固定回放池的采样分布对照](t5-pool.md) | [C1.1](../C_expo_base/C1_vla/C1.1_replay_bc/README.md) | [C1-v2.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/C1-v2.0) |
| 22 | [冻结 Q 评分与监督筛选](t5-q.md) | [C1.3](../C_expo_base/C1_vla/C1.3_q_relabel/README.md) | [C1-v2.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/C1-v2.0) |
| 23 | [FORCE 候选动作重标](t5-force.md) | [C1.3](../C_expo_base/C1_vla/C1.3_q_relabel/README.md) | [C1-v2.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/C1-v2.0) |
| 24 | [EXPO 基座的长短目标对照](t5-general.md) | [C4](../archive/README.md) 暂停 | 随主分支提供 |
| 25 | [动作重标与 Q 软蒸馏复核](t5-distill.md) | [C1.3](../C_expo_base/C1_vla/C1.3_q_relabel/README.md) | [C1-v2.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/C1-v2.0) |
| 26 | [双卡在线强化学习旧版](t5-dual.md) | [C5](../C_expo_base/C5_online_rl/README.md) 历史对照 | [C5-v1.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/C5-v1.0) |
| 27 | [三卡 C 组在线训练 180 局](t5-triple.md) | [C5](../C_expo_base/C5_online_rl/README.md) | [C5-v1.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/C5-v1.0) |
| 28 | [独立动作种子的留出评估](t5-holdout.md) | [C5](../C_expo_base/C5_online_rl/README.md) | [C5-v1.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/C5-v1.0) |
| 29 | [三卡 C 组续训至 300 局](t5-resume.md) | [C5](../C_expo_base/C5_online_rl/README.md) | [C5-v1.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/C5-v1.0) |
| 30 | [五张 RTX 5090 的三任务接续](multi-5090.md) | [工具](../tools/README.md) 调度工具 | 随主分支提供 |
