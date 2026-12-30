# C　EXPO 基座调整

把动作生成和动作选择分开评估。C1–C3 追查回放与监督，C5 检查在线训练的稳定性。

| 实验 | 用途与结果 | 版本 |
| --- | --- | --- |
| [C1　成功回放与 VLA 微调](C1_replay_bc/README.md) | 三个种子各测 30 局，纯专家组成功 27、27、25 局，混合组为 18、16、14 局。 | [C1-v1.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/C1-v1.0) |
| [C2　成功轨迹的局部动作质量](C2_action_quality/README.md) | 184 个切点各配 3 次，原动作成功 476/552，替代动作成功 478/552。 | [C2-v1.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/C2-v1.0) |
| [C3　Q 评分、动作筛选与动作重标注](C3_q_relabel/README.md) | 任务 5 固定池中，Q 软蒸馏比随机替换多成功 3 和 4 局。任务 1 未复现同样收益。 | [C3-v1.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/C3-v1.0) |
| [C5　冻结 VLA 的在线训练与 300 局续训](C5_online_rl/README.md) | 第 60 局为 9/30，第 300 局主评 27/30。同一权重更换评估种子后为 22/30。 | [C5-v1.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/C5-v1.0) |

## 按旧记录查找

- [C1](C1_replay_bc/README.md) 收录 16、17、21。历史回放、专家示范、初始权重与抽样清单。16 是数据来源审计，17 和 21 的数据组成与更新预算不同。
- [C2](C2_action_quality/README.md) 收录 18、19、20。原始回放、初态与动作切点、16 的抽样审计产物及冻结接管策略。19 按旧动作开环复演，20 允许重新决策。
- [C3](C3_q_relabel/README.md) 收录 22、23、25、13。固定池、分支结果、冻结 Q 与编码器、候选集及任务 1 联调断点。13 修改监督动作，单列为迁移对照。
- [C5](C5_online_rl/README.md) 收录 26、27、28、29。混合 SFT 权重、专家数据、回放和训练回执。29 必须接 27 的三卡断点，不能使用 26 的双卡入口。

[C4 长短目标](../archive/README.md)已经搁置。C0 预留给另行开展的普通 EXPO 五任务复现，本次不发布。

[返回项目](../../README.md)　[旧编号对照](../versions/README.md)
