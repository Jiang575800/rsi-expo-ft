# B2 从教师引导到撤掉教师，整套在线训练能否跑通？

[三条路线](https://github.com/Jiang575800/rsi-expo-ft#readme)　[下载 B2-v1.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/B2-v1.0)　[数据表](results/summary.csv)　[配置与源码清单](configs/experiment.json)

**本版仅记录全链路联调，不能用于验证或否定事后语言重标注的效果。** 在 LIBERO-90 任务 1 中，规划器把主令拆成关屉和放碗。教师看画面选择当前指令，局末再回看轨迹，仿真器核准完成子目标的动作片段。我们检查这些片段能否进入训练，以及撤掉教师后机器人能否独立执行。

## 从小规模试跑到联合更新

旧 08 从成功局取片段，仅更新 LoRA 5 次，更新前后均撤掉教师，成功数均为 3/5 局。旧 09 接入在线采集，允许从失败局提取合格片段，保留原任务奖励。完成 10 次联合更新后，单测 VLA 和完整 EXPO 各从 1/5 到 3/5。两轮各自验证流程，样本量很小。

旧 12 在训练种子 621、622 下各跑两组。两组每 10 步询问教师，使用相同的专家抽样。开启组每次另抽 2 个核准窗口做辅助监督，关闭组省去该项。每组预热 10 局，共做 64 次联合更新，评分网络更新 1280 次。旧 14 补齐 621 在相同环境的训练前评测。

## 撤教师检查

只给主令，每局最多 250 步，抽屉关闭且碗在柜顶才算成功。每格为相同 30 个布局配动作种子 812701、812702 的成功局数，分母均为 60。单测 VLA 执行首候选，完整 EXPO 从原始和编辑候选中按评分选择。

| 执行方式 | 训练种子 | 训练前 | 关闭辅助监督 | 开启辅助监督 |
| --- | ---: | ---: | ---: | ---: |
| VLA | 621 | 32 | 15 | 14 |
| VLA | 622 | 32 | 15 | 15 |
| EXPO | 621 | 25 | 9 | 23 |
| EXPO | 622 | 36 | 23 | 2 |

两组更新后各自采集，动作与回放随策略分化，VLA、评分网络和编辑器同时变化。开关结果无法判断语言重标注本身的效果。单独检验换标签的收益请看 [B1](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/B1-v1.0)。

## 诊断附录（旧 15）

仅对 622 开启组交叉换件。只换入训练后的 VLA 得 21/60，只换入训练后的其余组件得 12/60。这次事后排查未分离评分和编辑的作用。

## 从哪里读代码

旧编号保留用于查阅原实验。表中先列主入口，再列同一流程的配置、执行与分析脚本。

| 旧版 | 用途 | 源码 |
| --- | --- | --- |
| [08](https://github.com/Jiang575800/rsi-expo-ft/blob/main/experiments/versions/t1-agent.md) | 三阶段智能体与离线微调 | [`agents.py`](train/08_离线试跑/agents.py)　[`live.py`](train/08_离线试跑/live.py)　[`label.py`](train/08_离线试跑/label.py)　[`learn.py`](train/08_离线试跑/learn.py) |
| [09](https://github.com/Jiang575800/rsi-expo-ft/blob/main/experiments/versions/t1-online.md) | 单卡三阶段在线强化学习 | [`run1.py`](train/09_在线试跑/run1.py)　[`cycle.py`](train/09_在线试跑/cycle.py)　[`optimize.py`](train/09_在线试跑/optimize.py)　[`rules.py`](train/09_在线试跑/rules.py) |
| [12](https://github.com/Jiang575800/rsi-expo-ft/blob/main/experiments/versions/t1-teacher.md) | 联合训练与撤教师联调 | [`run1.py`](train/12_动态联调/bundle/run1.py)　[`cycle.py`](train/12_动态联调/bundle/cycle.py)　[`optimize.py`](train/12_动态联调/bundle/optimize.py)　[`verify.py`](train/12_动态联调/verify.py) |
| [14](https://github.com/Jiang575800/rsi-expo-ft/blob/main/experiments/versions/t1-baseline.md) | 种子 621 同机初评 | [`proof.py`](evaluation/14_同机初评/bundle/proof.py)　[`run1.py`](evaluation/14_同机初评/bundle/run1.py)　[`cycle.py`](evaluation/14_同机初评/bundle/cycle.py) |
| [15](https://github.com/Jiang575800/rsi-expo-ft/blob/main/experiments/versions/t1-swap.md) | 只读组件交叉诊断 | [`swap_proof.py`](analysis/15_交叉诊断/bundle/swap_proof.py)　[`swap_restore.py`](analysis/15_交叉诊断/bundle/swap_restore.py)　[`cycle.py`](analysis/15_交叉诊断/bundle/cycle.py) |

## 在仓库根目录核对和导出

使用 Python 3.12。第一条只读检查，第二条在仓库外新建目录。两条命令都不会启动训练或调用教师。

```sh
python3 -B experiments/snapshot.py --experiment B2
python3 -B experiments/snapshot.py --experiment B2 --export ../B2-v1.0-export
```

**复现实验还需要**　同机起始权重、专家示范、教师菜单与服务、轨迹和运行回执。10、11 仅供构建复用。14 是初评，15 只用于诊断。

按[导出与数据说明](../../README.md)在导出副本中运行。历史脚本按原路径查找依赖，直接移动或单独启动文件可能缺少相邻模块。旧版采用的实际参数以对应脚本为准。公开汇总可以复核表中数字，重新训练或逐局复演还需外部资产。
