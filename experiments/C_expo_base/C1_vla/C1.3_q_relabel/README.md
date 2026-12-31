# C1.3 用 Q 给动作打分，能教出更好的 VLA 吗？

[微调路线](../README.md)　[三条路线](https://github.com/Jiang575800/rsi-expo-ft#readme)　[下载 C1-v2.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/C1-v2.0)　[数据表](results/summary.csv)　[配置与源码清单](configs/experiment.json)

C1.2 发现，直接换掉局部动作有时能救回一局，有时也会丢掉一局。这里检验动作价值网络 Q 能否指出哪些动作值得模仿。B1 保留动作、改训练指令。本组保留指令，改变动作标签或它在损失中的权重。

## 任务 5 从屏蔽到替换

机器人要在 200 步内将布丁放进抽屉并关好。固定混合微调起点、专家和在线回放池，冻结评分与编辑组件，更新 VLA 的 LoRA 参数 260 次。用种子 42 在初态 20–49 直接测第一条候选动作。

| 实验与训练种子 | 原样 | 干预一 | 干预二 |
| --- | ---: | ---: | ---: |
| 22 · 142 | 15/30 | 随机屏蔽 14/30 | 低分屏蔽 14/30 |
| 22 · 242 | 14/30 | 随机屏蔽 15/30 | 低分屏蔽 16/30 |
| 23 · 842 | 11/30 | 随机替换 19/30 | Q 加权 22/30 |
| 23 · 942 | 13/30 | 随机替换 20/30 | Q 加权 24/30 |

22 以原动作 Q 减去四条候选的平均 Q 衡量相对优势，在同轨迹、同阶段屏蔽等量监督。低分屏蔽平均只比随机多成功 0.5 局。23 由初始模型生成四条候选，平均 Q 高于原动作时才改前五步。随机组从四条中均匀抽取，加权组先去掉低于均分的候选，再按分数抽取。

两次三卡训练中，随机替换已比原样平均多成功 7.5 局。加权组再多 3.5 局，按布局重采样的 95% 区间为 0 至 7.5 局。842 组只计专家损失还得到 23/30。25 在 24 个状态上复算，筛后均匀抽取与筛后加权的期望成功数分别为 21.17、21.62。旧 25 只测执行。后续 [C1.4](../C1.4_weighting/README.md) 已补齐筛后均匀组的实际训练。

## 任务 1 能否复现收益

13 从在线教师与事后重标注都开启的第 64 次更新出发，固定其他组件，再训练 64 次 LoRA。训练种子 621、622，各用 30 个布局、动作种子 812701 和 812702，撤掉教师后在 250 步内关屉并把碗放上柜顶。

| 成功窗口监督 | 不计损失 | 原动作 | 随机替换 | Q 加权 |
| --- | ---: | ---: | ---: | ---: |
| 完整 EXPO | 21/120 | 21/120 | 15/120 | 13/120 |
| 单独 VLA | 30/120 | 25/120 | 20/120 | 16/120 |

622 的完整策略四组均为零，难以分辨差异。任务 5 的收益不能全部归给 Q 加权，任务 1 也未重现。同批合格候选中的加权效果见 [C1.4 训练补测](../C1.4_weighting/README.md)。

## 从哪里读代码

旧编号保留用于查阅原实验。表中先列主入口，再列同一流程的配置、执行与分析脚本。

| 旧版 | 用途 | 源码 |
| --- | --- | --- |
| [22](https://github.com/Jiang575800/rsi-expo-ft/blob/main/experiments/versions/t5-q.md) | 冻结 Q 评分与监督筛选 | [`q72.py`](train/22_Q筛选/q72.py)　[`qscore.py`](train/22_Q筛选/qscore.py)　[`qmask.py`](train/22_Q筛选/qmask.py)　[`qtrain.py`](train/22_Q筛选/qtrain.py) |
| [23](https://github.com/Jiang575800/rsi-expo-ft/blob/main/experiments/versions/t5-force.md) | FORCE 候选动作重标 | [`ftrain.py`](train/23_FORCE/ftrain.py)　[`fcandidate.py`](train/23_FORCE/fcandidate.py)　[`floss.py`](train/23_FORCE/floss.py)　[`fbranch.py`](train/23_FORCE/fbranch.py) |
| [25](https://github.com/Jiang575800/rsi-expo-ft/blob/main/experiments/versions/t5-distill.md) | 动作重标与 Q 软蒸馏复核 | [`relabel_check.py`](analysis/25_软蒸馏/relabel_check.py)　[`test_relabel.py`](analysis/25_软蒸馏/test_relabel.py) |
| [13](https://github.com/Jiang575800/rsi-expo-ft/blob/main/experiments/versions/t1-q.md) | 成功轨迹的 Q 引导动作重标 | [`engine.py`](train/13_任务1动作重标/bundle/engine.py)　[`study.py`](train/13_任务1动作重标/bundle/study.py)　[`run1.py`](train/13_任务1动作重标/bundle/run1.py) |

## 在仓库根目录核对和导出

使用 Python 3.12。第一条只读检查，第二条在仓库外新建目录。两条命令都不会启动训练或调用教师。

```sh
python3 -B experiments/snapshot.py --experiment C1.3
python3 -B experiments/snapshot.py --experiment C1.3 --export ../C1.3-export
```

**复现实验还需要**　固定池、分支结果、冻结 Q 与编码器、候选集及任务 1 联调断点。13 修改监督动作，单列为迁移对照。

按[导出与数据说明](../../../README.md)在导出副本中运行。历史脚本按原路径查找依赖，直接移动或单独启动文件可能缺少相邻模块。旧版采用的实际参数以对应脚本为准。公开汇总可以复核表中数字，重新训练或逐局复演还需外部资产。
