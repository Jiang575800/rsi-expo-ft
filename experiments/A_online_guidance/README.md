# A　在线引导

机器人应该在什么时候听到下一条提示？冻结模型，先用仿真状态判断，再检验只看相机画面能做到什么。

| 实验 | 用途与结果 | 版本 |
| --- | --- | --- |
| [A1　在线引导的介入时机与跨任务检验](A1_guidance_effect/README.md) | 任务 1 关稳后提醒放碗，345/690 → 402/690。任务 5 立即切令下降 3.08 个百分点。 | [A1-v1.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/A1-v1.0) |
| [A2　视觉教师自主判断介入时机](A2_visual_teacher/README.md) | 同批 30 局中，无提示 14 局成功，仿真判定 18 局，视觉判定 15 局。 | [A2-v1.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/A2-v1.0) |

## 按旧记录查找

- [A1](A1_guidance_effect/README.md) 收录 01、03、04。仿真布局、停滞现场、冻结策略、配对种子和任务菜单。先看 04 的跨任务报告，再回看 01 和 03 如何选时。
- [A2](A2_visual_teacher/README.md) 收录 02、07。冻结策略、双视角画面、同批动作前缀、对照初态与教师服务。先看 07 的逐次评估，再读 02 的稀疏调用。

[返回项目](../../README.md)　[旧编号对照](../versions/README.md)
