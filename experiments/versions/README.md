# LIBERO 实验版本目录

按实验问题选择版本。点实验名查看设计、代码入口和备注，点标签浏览固定版本，点 ZIP 下载对应源码。每个实验标签指向单独的提交，包含 [V4 基座](https://github.com/Jiang575800/rsi-expo-ft/tree/v4-base)、该实验脚本和复用的代码。累计开发记录保留在[合集分支](https://github.com/Jiang575800/rsi-expo-ft/tree/codex/libero-experiments)。

- **任务 1**　区分在线换指令、事后改语言标签和按 Q 值改动作标签。初评与交叉评估只做推理。
- **任务 5**　双卡和三卡都有 `train180.py`，但更新规则不同。300 局续训只接三卡 C 组。E180R 指磁盘恢复后重新评估的起点。
- **阅读范围**　表中列出实验问题和设计。回合数、组别和评估时点以方案为准，已完成的部分以运行回执为准。

## 任务 1 · 关屉后把黑碗放到柜顶

| 实验与备注 | 类型 | 要回答的问题 | 固定版本 | 源码 |
| --- | --- | --- | --- | --- |
| [停滞现场复判](t1-review.md) | 复判 | 重新判断是否切换指令，能否帮助机器人在关屉后转向黑碗？ | [`t1-review-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t1-review-v1) | [ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t1-review-v1.zip) |
| [单卡稀疏语言引导](t1-guide.md) | 采集 | 让教师根据本局画面选择介入时刻，比借用另一局的介入时刻更有效吗？ | [`t1-guide-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t1-guide-v1) | [ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t1-guide-v1.zip) |
| [关屉后的介入时机](t1-timing.md) | 对照 | 抽屉关稳后，立即提醒放碗还是再等一段时间更合适？ | [`t1-timing-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t1-timing-v1) | [ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t1-timing-v1.zip) |
| [阶段切换的跨任务检验](t1-stage.md) | 跨任务 | 首个子目标完成后切换短令的策略，能否迁移到其他连续操作？ | [`t1-stage-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t1-stage-v1) | [ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t1-stage-v1.zip) |
| [事后语言重标注先导](t1-hindsight.md) | 微调 | 对同一段放碗动作改用子任务指令训练，能否提高撤去教师后的整任务成功率？ | [`t1-hindsight-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t1-hindsight-v1) | [ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t1-hindsight-v1.zip) |
| [事后重标注扩样](t1-scale.md) | 扩样 | 放碗短令带来的变化能否在独立采集池和更多训练种子上重现？ | [`t1-scale-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t1-scale-v1) | [ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t1-scale-v1.zip) |
| [逐次视觉判断关屉](t1-drawer.md) | 采集 | 每次重规划都观察抽屉，能否更准确地选中第一次放碗提示的时刻？ | [`t1-drawer-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t1-drawer-v1) | [ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t1-drawer-v1.zip) |
| [三阶段智能体与离线微调](t1-agent.md) | 微调 | 任务规划、实时选令和事后标注能否协同产生可用于微调的动作片段？ | [`t1-agent-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t1-agent-v1) | [ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t1-agent-v1.zip) |
| [单卡三阶段在线强化学习](t1-online.md) | 在线训练 | 教师参与采集后，学生能否通过在线更新独立完成关屉和放碗？ | [`t1-online-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t1-online-v1) | [ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t1-online-v1.zip) |
| [三卡分片在线强化学习](t1-three.md) | 在线训练 | 从同一混合 SFT 权重重新初始化后，三卡分片能否执行完整的在线采集与联合更新流程？ | [`t1-three-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t1-three-v1) | [ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t1-three-v1.zip) |
| [每 10 步动态选令](t1-dynamic.md) | 在线训练 | 允许教师多次调整指令后，训练得到的策略能否在没有教师时完成任务？ | [`t1-dynamic-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t1-dynamic-v1) | [ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t1-dynamic-v1.zip) |
| [动态教师与事后重标开关对照](t1-teacher.md) | 训练对照 | 在线教师继续参与采集时，加入局后重标监督能否改善撤教师后的策略？ | [`t1-teacher-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t1-teacher-v1) | [ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t1-teacher-v1.zip) |
| [成功轨迹的 Q 引导动作重标](t1-q.md) | 离线微调 | 成功轨迹中的原动作、按 Q 值选择的候选和随机候选，哪种更适合监督 VLA？ | [`t1-q-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t1-q-v1) | [ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t1-q-v1.zip) |
| [种子 621 同机初评](t1-baseline.md) | 初评 | 在相同运行环境下，怎样建立能够与训练后逐局配对的训练前基线？ | [`t1-baseline-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t1-baseline-v1) | [ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t1-baseline-v1.zip) |
| [种子 622 的组件交叉评估](t1-swap.md) | 交叉评估 | 训练前后分别替换 VLA 和其余在线组件时，整任务表现如何变化？ | [`t1-swap-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t1-swap-v1) | [ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t1-swap-v1.zip) |

## 任务 5 · 布丁入屉并关屉

| 实验与备注 | 类型 | 要回答的问题 | 固定版本 | 源码 |
| --- | --- | --- | --- | --- |
| [双关基线与冻结策略对照审计](t5-audit.md) | 审计 | 关闭在线引导和事后重标注后，更新 VLA 与冻结 VLA 的差异出现在哪个阶段？ | [`t5-audit-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t5-audit-v1) | [ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t5-audit-v1.zip) |
| [固定回放的四组离线行为克隆](t5-bc.md) | 离线训练 | 控制抽样顺序后，在线成功动作、局部替换和学习率分别怎样影响 VLA？ | [`t5-bc-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t5-bc-v1) | [ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t5-bc-v1.zip) |
| [成功轨迹的分段动作质量](t5-quality.md) | 分析 | 成功局中哪些动作阶段耗时较长，又有多少训练窗口反复覆盖这些阶段？ | [`t5-quality-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t5-quality-v1) | [ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t5-quality-v1.zip) |
| [单块五步跳过复演](t5-skip.md) | 开环复演 | 从成功轨迹中去掉一段五步动作后，余下的原动作能否完成任务？ | [`t5-skip-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t5-skip-v1) | [ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t5-skip-v1.zip) |
| [同状态五步闭环分支](t5-branch.md) | 闭环评估 | 从完全相同的状态出发，保留原五步或由冻结策略重新生成，后续成功率有何差异？ | [`t5-branch-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t5-branch-v1) | [ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t5-branch-v1.zip) |
| [固定回放池的采样分布对照](t5-pool.md) | 采样对照 | 固定训练预算后，初态分布和动作阶段分布能否解释混合回放带来的差异？ | [`t5-pool-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t5-pool-v1) | [ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t5-pool-v1.zip) |
| [冻结 Q 评分与监督筛选](t5-q.md) | 筛选对照 | 屏蔽低优势动作块，能否比随机屏蔽相同监督量更有效地改善 VLA？ | [`t5-q-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t5-q-v1) | [ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t5-q-v1.zip) |
| [FORCE 候选动作重标](t5-force.md) | 动作重标 | 在固定成功回放中，替换部分动作标签是否优于保留或屏蔽这些标签？ | [`t5-force-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t5-force-v1) | [ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t5-force-v1.zip) |
| [EXPO 基座的长短目标对照](t5-general.md) | 泛化评估 | 从入屉延长到入屉并关屉后，在线行为克隆对策略表现的影响是否改变？ | [`t5-general-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t5-general-v1) | [ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t5-general-v1.zip) |
| [动作重标与 Q 软蒸馏复核](t5-distill.md) | 复核 | 将候选筛选和筛选后的概率加权拆开后，各自带来多少增量？ | [`t5-distill-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t5-distill-v1) | [ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t5-distill-v1.zip) |
| [双卡在线强化学习旧版](t5-dual.md) | 在线训练 | 延长在线交互后，冻结 VLA、原始混合监督和仅示范监督的表现如何变化？ | [`t5-dual-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t5-dual-v1) | [ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t5-dual-v1.zip) |
| [三卡 C 组在线训练 180 局](t5-triple.md) | 在线训练 | 冻结 VLA 后，按完整回合结算更新的 EXPO 在不同训练阶段表现如何？ | [`t5-triple-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t5-triple-v1) | [ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t5-triple-v1.zip) |
| [独立动作种子的留出评估](t5-holdout.md) | 留出评估 | 环境初态保持不变时，更换动作随机种子会怎样影响各检查点的相对表现？ | [`t5-holdout-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t5-holdout-v1) | [ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t5-holdout-v1.zip) |
| [三卡 C 组续训至 300 局](t5-resume.md) | 续训 | 从第 180 局的磁盘断点继续训练，完整 EXPO 在后续 120 局中如何变化？ | [`t5-resume-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t5-resume-v1) | [ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t5-resume-v1.zip) |

## 多任务 · 训练调度

| 实验与备注 | 类型 | 要回答的问题 | 固定版本 | 源码 |
| --- | --- | --- | --- | --- |
| [五张 RTX 5090 的三任务接续](multi-5090.md) | 调度 | 怎样在同一套资源和准入规则下筛选三项组合任务，并依次安排训练？ | [`multi-5090-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/multi-5090-v1) | [ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/multi-5090-v1.zip) |

## 查版本和维护版本

- `v4-base` 固定公共起点。`t1-` 和 `t5-` 分别表示任务 1 和任务 5，`multi-` 表示跨任务。末尾的 `-v1` 是该实验首次独立发布的版本号，与基座代数分开计数。
- 每个版本的 `experiments/snapshot.json` 列出校验范围。早期脚本可能作为后续版本的构建依赖出现，实际入口见各版本 README。八个跨实验汇总、导出和监测脚本只留在合集的 [six_gpu](../six_gpu/) 下。
- 新实验使用独立目录和名称，在说明中记录基座、对照、预算、外部输入和入口。修订同一实验时从其固定提交继续，更新清单并创建 `-v2` 等新标签，保留旧标签和旧说明。无需为每个版本长期保留分支。
- [版本清单](index.json)记录标签、提交、主要入口和依赖版本。下列命令在本地核对标签与提交，第二条展示续训版相对基座的改动。需要本地已有对应标签，可先执行 `git fetch origin --tags`。

```sh
python3 -B experiments/versions/check.py
git diff --stat v4-base t5-resume-v1 -- experiments/
```

[合集代码与导出方法](../README.md) · [返回仓库首页](../../README.md)
