# C　EXPO 基座调整

C 路线分三个版本。**[C0](C0_libero5/README.md) 复现论文中的普通 EXPO 基线。[C123](C123.md) 研究 VLA 应该模仿哪些动作。[C5](C5_online_rl/README.md) 冻结 VLA，单独研究在线训练。**

[C1 发现现象](C1_replay_bc/README.md) → [C2 检验一种解释](C2_action_quality/README.md) → [C3 尝试改进监督](C3_q_relabel/README.md)。C2 只测试执行时换动作的影响，尚未证实退化的原因。C3 直接改变训练标签，检验方法能否改善微调后的表现。

| 实验 | 用途与结果 | 版本 |
| --- | --- | --- |
| [C0　LIBERO-90 五任务复现](C0_libero5/README.md) | 369 局训练、140 局固定评估。29 和 28 已复测，60、79、2 仅初测。附各任务学习曲线与论文图 7 对照。 | [C0-v1.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/C0-v1.0) |
| [C123　成功回放与 VLA 动作监督](C123.md) | C1 发现混入成功回放后退化。C2 换掉五步动作未见明确净收益。C3 转向改变训练动作，任务 5 有改善，任务 1 未复现。 | [C123-v1.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/C123-v1.0) |
| [C5　冻结 VLA 的在线训练与 300 局续训](C5_online_rl/README.md) | 第 60 局为 9/30，第 300 局主评 27/30。同一权重更换评估种子后为 22/30。 | [C5-v1.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/C5-v1.0) |

## 按旧记录查找

- [C1](C1_replay_bc/README.md) 收录 16、17、21。历史回放、专家示范、初始权重与抽样清单。16 是数据来源审计，17 和 21 的数据组成与更新预算不同。
- [C2](C2_action_quality/README.md) 收录 18、19、20。原始回放、初态与动作切点、16 的抽样审计产物及冻结接管策略。19 按旧动作开环复演，20 允许重新决策。
- [C3](C3_q_relabel/README.md) 收录 22、23、25、13。固定池、分支结果、冻结 Q 与编码器、候选集及任务 1 联调断点。13 修改监督动作，单列为迁移对照。
- [C5](C5_online_rl/README.md) 收录 26、27、28、29。混合 SFT 权重、专家数据、回放和训练回执。29 必须接 27 的三卡断点，不能使用 26 的双卡入口。

[C4 长短目标](../archive/README.md)已经搁置。C0 使用论文原版任务编号，任务 29、28、60、79、2 与旧实验流水号分开记录。

[返回项目](../../README.md)　[旧编号对照](../versions/README.md)
