# 三 · 哪个环节让 EXPO 学得更好或更差？

机器人先用视觉语言动作模型（VLA）提出一组动作，编辑器再提出修改方案，Q 网络给候选打分，选出实际执行的动作。**单测 VLA** 直接执行第一条候选。**完整 EXPO** 还经过编辑和评分。两种成绩对应不同问题。

## 先区分训练数据和动作选择

[16 历史诊断](t5-audit.md)从同一个训练后模型出发，保留评分与编辑组件，只把生成动作的 VLA 换回起点。另一次训练从起点开始就冻结 VLA。前者检查哪个部件发生了变化，后者改变整段训练过程。它们都关闭了语言教师和事后重标注。16 留作历史参照，当前训练协议看 26–29。

[17 四组离线实验](t5-bc.md)让机器人不再采集新数据，只让 VLA 模仿固定的动作片段，比较纯示范、混入在线成功动作、局部替换和降低学习率。[21 固定池](t5-pool.md)再换训练随机种子，检查初态与动作阶段的采样分布。[24 长短目标](t5-general.md)把同一场景拆成“入屉”和“入屉再关屉”，分别评估单独 VLA 与整机。

## 成功一局是否意味着每五步都值得学？

18 先找出反复抽到的动作。19 直接删去五步，让机械臂继续执行原来录下的动作。删掉接近布丁的动作后，后面照旧闭爪可能抓空。这时失败既可能因为那五步重要，也可能因为后面的动作已经不合适。

20 改成从同一现场分两路。一边执行原来的五步，一边让初始模型另做五步。随后两边都根据新的相机画面重新决定动作。这样才允许机器人自行修正。19 和 20 都只检查执行过程，判断哪些片段适合教给模型还要看训练实验。

## 从筛掉动作，到替换动作

- 22 给过去的动作打分，比较屏蔽低分监督与随机屏蔽相同数量的监督。
- 23 在指定位置生成四条动作候选，比较原样、随机候选和按 Q 选取。25 复算只筛掉低分候选与进一步加权的差异，分支执行的期望成功数不能当作模型训练后的成绩。
- 13 把这个问题带回任务 1。取 12 开启组训练后的模型，再用成功轨迹做离线微调，比较不计成功片段损失、原动作、按 Q 选取和均匀随机选取。这里改的是动作目标。05–06 改的是语言标签。
- 15 只在任务 1 的种子 622 上交叉替换 VLA 与其余组件。只推理，无新增训练，供排查退化时使用。

## 最后看在线训练能否保住效果

26 和 27 共同可比的原始评估点是第 60 局。卡数、更新频率、批量与学习率同时变化，不能只按卡数解释差异。28 只改变评估动作种子。29 从 27 的三卡 C 组断点接续，先记录重载后的 E180R，再和续训后的留出评估比较。训练期成功数和留出评估分两张表统计。

## 训练与评估代码

| 旧编号与代码说明 | 在这条路线中的作用 | 固定版本 |
| --- | --- | --- |
| [17 固定回放的四组离线行为克隆](t5-bc.md) | 固定数据，检查动作监督。 | [`t5-bc-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t5-bc-v1) · [ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t5-bc-v1.zip) |
| [21 固定回放池的采样分布对照](t5-pool.md) | 更换训练种子和抽样分布。 | [`t5-pool-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t5-pool-v1) · [ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t5-pool-v1.zip) |
| [24 EXPO 基座的长短目标对照](t5-general.md) | 同一场景比较两种目标。 | [`t5-general-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t5-general-v1) · [ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t5-general-v1.zip) |
| [18 成功轨迹的分段动作质量](t5-quality.md) | 定位耗时和抽样频繁的阶段。 | [`t5-quality-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t5-quality-v1) · [ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t5-quality-v1.zip) |
| [19 单块五步跳过复演](t5-skip.md) | 删去五步，按旧动作继续。 | [`t5-skip-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t5-skip-v1) · [ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t5-skip-v1.zip) |
| [20 同状态五步闭环分支](t5-branch.md) | 换掉五步，之后允许重新决策。 | [`t5-branch-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t5-branch-v1) · [ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t5-branch-v1.zip) |
| [22 冻结 Q 评分与监督筛选](t5-q.md) | 只屏蔽损失，不替换标签。 | [`t5-q-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t5-q-v1) · [ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t5-q-v1.zip) |
| [23 FORCE 候选动作重标](t5-force.md) | 在固定位置改动作监督。 | [`t5-force-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t5-force-v1) · [ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t5-force-v1.zip) |
| [25 动作重标与 Q 软蒸馏复核](t5-distill.md) | 将候选筛选和权重影响分开。 | [`t5-distill-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t5-distill-v1) · [ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t5-distill-v1.zip) |
| [13 成功轨迹的 Q 引导动作重标](t1-q.md) | 回到任务 1，检验成功动作重标。 | [`t1-q-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t1-q-v1) · [ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t1-q-v1.zip) |
| [26 双卡在线强化学习旧版](t5-dual.md) | 保留双卡第 60 局对照。 | [`t5-dual-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t5-dual-v1) · [ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t5-dual-v1.zip) |
| [27 三卡 C 组在线训练 180 局](t5-triple.md) | 三卡训练和续训起点。 | [`t5-triple-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t5-triple-v1) · [ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t5-triple-v1.zip) |
| [28 独立动作种子的留出评估](t5-holdout.md) | 检查评估对动作随机性的敏感程度。 | [`t5-holdout-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t5-holdout-v1) · [ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t5-holdout-v1.zip) |
| [29 三卡 C 组续训至 300 局](t5-resume.md) | 区分磁盘恢复与继续训练。 | [`t5-resume-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t5-resume-v1) · [ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t5-resume-v1.zip) |

## 附录 · 历史诊断

| 旧编号与代码说明 | 在这条路线中的作用 | 固定版本 |
| --- | --- | --- |
| [15 种子 622 的组件交叉评估](t1-swap.md) | 仅诊断。与 12 的训练前后评估配合使用。 | [`t1-swap-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t1-swap-v1) · [ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t1-swap-v1.zip) |
| [16 双关基线与冻结策略对照审计](t5-audit.md) | 历史配置。为 17 提供回放依据，不能与 27 直接比较。 | [`t5-audit-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t5-audit-v1) · [ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t5-audit-v1.zip) |

[返回研究目录](README.md) · [第一条 · 在线引导](guidance.md) · [部署与校验](../README.md)
