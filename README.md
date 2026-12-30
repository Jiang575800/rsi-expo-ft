# RSI 在 LIBERO 上的机器人学习实验

这里主要研究两个任务。任务 1 要关好抽屉并把黑碗放上柜顶，任务 5 要把布丁放进抽屉并关好。A 研究执行时何时提醒机器人，B 研究事后怎样给动作配指令，C 研究基座该怎样生成和选择动作。

[第四版基座 `f868e44`](https://github.com/Jiang575800/rsi-expo-ft/tree/v4-base)　[运行与导出](experiments/README.md)　[旧编号对照](experiments/versions/README.md)　[八个独立版本](https://github.com/Jiang575800/rsi-expo-ft/releases)

**重标注的独立证据请看 [B1](experiments/B_language_relabel/B1_fixed_replay/README.md)。** B2 仅记录在线选令、局末复核、联合更新和撤教师评测能否顺利衔接。训练后采到的轨迹也在变，联调结果不能证明或否定重标注模块的效果。

## [A　在线引导](experiments/A_online_guidance/README.md)

机器人应该在什么时候听到下一条提示？冻结模型，先用仿真状态判断，再检验只看相机画面能做到什么。

| 实验 | 用途与结果 | 版本 |
| --- | --- | --- |
| [A1　在线引导的介入时机与跨任务检验](experiments/A_online_guidance/A1_guidance_effect/README.md) | 任务 1 关稳后提醒放碗，345/690 → 402/690。任务 5 立即切令下降 3.08 个百分点。 | [A1-v1.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/A1-v1.0) |
| [A2　视觉教师自主判断介入时机](experiments/A_online_guidance/A2_visual_teacher/README.md) | 同批 30 局中，无提示 14 局成功，仿真判定 18 局，视觉判定 15 局。 | [A2-v1.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/A2-v1.0) |

## [B　事后语言重标注](experiments/B_language_relabel/README.md)

只用 B1 判断语言重标注本身的作用。B2 记录从选令、局后审核到更新和撤教师评测的联调过程。

| 实验 | 用途与结果 | 版本 |
| --- | --- | --- |
| [B1　固定动作下的语言重标注](experiments/B_language_relabel/B1_fixed_replay/README.md) | 相同动作只换语言标签，52 条组从 52.13% 升至 58.13%，15 组配对均提高。 | [B1-v1.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/B1-v1.0) |
| [B2　全链路联调（仅检查流程）](experiments/B_language_relabel/B2_online_pipeline/README.md) | 选令、回放、联合更新和撤教师评测均已跑通。不能用这组结果验证或否定重标注模块。 | [B2-v1.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/B2-v1.0) |

## [C　EXPO 基座调整](experiments/C_expo_base/README.md)

把动作生成和动作选择分开评估。C1–C3 追查回放与监督，C5 检查在线训练的稳定性。

| 实验 | 用途与结果 | 版本 |
| --- | --- | --- |
| [C1　成功回放与 VLA 微调](experiments/C_expo_base/C1_replay_bc/README.md) | 三个种子各测 30 局，纯专家组成功 27、27、25 局，混合组为 18、16、14 局。 | [C1-v1.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/C1-v1.0) |
| [C2　成功轨迹的局部动作质量](experiments/C_expo_base/C2_action_quality/README.md) | 184 个切点各配 3 次，原动作成功 476/552，替代动作成功 478/552。 | [C2-v1.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/C2-v1.0) |
| [C3　Q 评分、动作筛选与动作重标注](experiments/C_expo_base/C3_q_relabel/README.md) | 任务 5 固定池中，Q 软蒸馏比随机替换多成功 3 和 4 局。任务 1 未复现同样收益。 | [C3-v1.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/C3-v1.0) |
| [C5　冻结 VLA 的在线训练与 300 局续训](experiments/C_expo_base/C5_online_rl/README.md) | 第 60 局为 9/30，第 300 局主评 27/30。同一权重更换评估种子后为 22/30。 | [C5-v1.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/C5-v1.0) |

## 怎样使用

查看一项实验时，先读它的结果表和对照条件，再进入源码。下载对应 Release 可获得以 V4 为公共起点的独立版本。主分支收录所有路线，共用的部署文件只维护一份。

```sh
python3 -B experiments/snapshot.py --experiment B1
python3 -B experiments/snapshot.py --experiment B1 --export ../B1-export
```

以上操作只做本地校验和导出。权重、专家数据、原始回放和站点配置需要另备。不同任务、评估种子与训练预算的成功率不能直接相加。

[第四版原始运行说明](scripts/libero_v4/运行说明.md)　[版本维护](docs/版本维护.md)　[EXPO-FT 上游说明](docs/EXPO-FT.md)
