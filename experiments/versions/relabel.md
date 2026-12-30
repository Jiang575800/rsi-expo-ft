# 二 · 事后语言重标注能否让机器人自己学会？

回看一次关屉放碗。机器人当时听到的是整条任务指令，但有十步只在把碗放上柜顶。训练时，把这段画面和**已经执行过的同一组动作**配上“把黑碗放上柜顶”。评测时只给完整任务，检查机器人能否自己完成。

## 05–06 先把语言的作用单独测出来

[05 小样本先导](t1-hindsight.md)和[06 独立采集池复验](t1-scale.md)是同一问题的两个阶段。固定动作、时间窗和训练预算，比较不加辅助监督、用完整主令回放、用子指令回放。后两组只换文字。

先导从少量成功轨迹取片段。复验另采三批轨迹，每批同时比较 13 条和 52 条，交叉五个训练种子。先在同一规模内计算“子指令减主令”，再比较两个规模的差值。后者才回答扩大数据量有没有额外帮助。

## 08–09 再接到实际训练里

**08 检查样本能否产生。** 规划端确定子目标，执行端根据当时可见画面选指令，结束后再看录像标出完成了哪个动作。这一轮只取成功局中通过物理检查的片段，用来小规模微调。

**09 检查边做边学能否运行。** 从混合 SFT 权重重新起步。即使整局失败，已完成的子动作也能单独核验，原始成败奖励保留。机器人与环境交互，回合结束后同时更新动作模型、评分网络和编辑器。比较训练前后在没有教师时的表现。只有前后比较，无法区分改善来自哪一个模块。

## 12 比较重标开关，14 校准起点

12 的每个训练种子都跑两组。两组都每十步向在线教师询问指令，也都用专家示范训练。一组每次额外抽两个核准片段做子任务监督，另一组关闭这项辅助监督。片段采集时可能已经听到同一句子指令，所以这里还包含“多学这些片段”的作用。每组更新 64 次后撤掉教师，只给主令。

- **开启减关闭**回答在动态教师已经参与的条件下，增设局后监督是否值得。两组会各自采集，差异也包含后续轨迹变化。
- **开启减训练前**回答训练完是否超过原来的机器人。[14 同机初评](t1-baseline.md)补齐种子 621 在同一环境的起点，避免用另一台机器碰巧相同的总分配对。
- 621、622 是两次训练的随机种子。每次评估使用 30 个布局，每个布局两套动作随机数。60 局不代表 60 个不同布局。

需要追查训练后哪个组件掉分，查看[第三条路线的 15](base.md)。[13](t1-q.md)会改变监督动作，与本页只改语言的问题不同。

| 旧编号与代码说明 | 在这条路线中的作用 | 固定版本 |
| --- | --- | --- |
| [05 事后语言重标注先导](t1-hindsight.md) | 先导对照，代码已包含在 06 中。 | [`t1-hindsight-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t1-hindsight-v1) · [ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t1-hindsight-v1.zip) |
| [06 事后重标注扩样](t1-scale.md) | 同一研究问题的扩样复验，建议从这里下载。 | [`t1-scale-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t1-scale-v1) · [ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t1-scale-v1.zip) |
| [08 三阶段智能体与离线微调](t1-agent.md) | 检查规划、选令、复核和微调。 | [`t1-agent-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t1-agent-v1) · [ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t1-agent-v1.zip) |
| [09 单卡三阶段在线强化学习](t1-online.md) | 接入在线联合训练。 | [`t1-online-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t1-online-v1) · [ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t1-online-v1.zip) |
| [12 动态教师与事后重标开关对照](t1-teacher.md) | 固定在线教师机制，切换事后监督。 | [`t1-teacher-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t1-teacher-v1) · [ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t1-teacher-v1.zip) |
| [14 种子 621 同机初评](t1-baseline.md) | 12 的训练前测量。 | [`t1-baseline-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t1-baseline-v1) · [ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t1-baseline-v1.zip) |

[返回研究目录](README.md) · [下一条 · EXPO 基座](base.md) · [部署与校验](../README.md)
