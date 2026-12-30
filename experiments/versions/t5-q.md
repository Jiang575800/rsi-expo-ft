# 冻结 Q 评分与监督筛选

现归入 [C3](../C_expo_base/C3_q_relabel/README.md)。

任务 5 · 布丁入屉并关屉 · 筛选对照 · [`t5-q-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t5-q-v1) · [下载源码 ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t5-q-v1.zip) · [全部实验](README.md)

[EXPO 基座](base.md) · 原编号 22

**研究问题**　屏蔽低优势动作块，能否比随机屏蔽相同监督量更有效地改善 VLA？

## 实验设计

- 用冻结 Q 对历史动作和同状态下的候选动作评分，按轨迹和阶段分层。
- 比较原样 B、屏蔽低优势块 L、等曝光随机屏蔽 R 和屏蔽高优势块 H。
- 按批恢复筛选范围内的监督总量，在留出初态上评估 VLA 的整任务表现。

## 代码入口

| 文件 | 用途 |
| --- | --- |
| [`q72.py`](../C_expo_base/C3_q_relabel/train/22_Q筛选/q72.py) | 按计划依次执行评分、筛选和训练 |
| [`qscore.py`](../C_expo_base/C3_q_relabel/train/22_Q筛选/qscore.py) | 计算冻结 Q 评分 |
| [`qmask.py`](../C_expo_base/C3_q_relabel/train/22_Q筛选/qmask.py) | 生成分层配平的动作权重 |
| [`qtrain.py`](../C_expo_base/C3_q_relabel/train/22_Q筛选/qtrain.py) | 运行固定池监督对照 |

## 备注与比较限制

- 随机屏蔽允许与低分集合重合。应同时核对两组实际重叠的监督次数。
- 执行分支中的 Q 排序和动作作为训练标签的价值需要分别评估。
- 导出时保留固定池清单和闭环分支清单。Q 目录同时放入固定池的 metrics.py、fixed_bc.py 和 plan.json，供脚本按原路径核验。

## 版本与依赖

基于 [V4 `f868e44`](https://github.com/Jiang575800/rsi-expo-ft/tree/v4-base)。清单校验 134 份文件，导出时还原 `output/` 下的 137 条部署路径。具体范围以标签内的 [snapshot.json](https://github.com/Jiang575800/rsi-expo-ft/blob/t5-q-v1/experiments/snapshot.json) 为准。

本版已包含来自[固定回放池的采样分布对照](https://github.com/Jiang575800/rsi-expo-ft/tree/t5-pool-v1)的复用代码，无需另行下载。

请按实验准备相应的任务资产、示范、模型、回放或历史记录。公开版本不含权重、私有数据、密钥或完整作业回执。启动历史脚本前须核对路径、资源和原排期。

## 离线核验

先下载本页的源码 ZIP 并解压，再从解压后的仓库根目录运行。合集分支的同名命令会校验全部实验。建议使用 Python 3.12。第一条检查文件和配置，第二条可选，只导出到仓库外尚不存在的目录。

```sh
python3 -B experiments/snapshot.py
python3 -B experiments/snapshot.py --export ../t5-q-v1-export
```

上述命令不会启动训练。若源码含 `__RSI_…__` 占位符，按[站点模板](https://github.com/Jiang575800/rsi-expo-ft/blob/t5-q-v1/experiments/site.example.json)在仓库外填写标识，导出时追加 `--settings ../site.local.json`。请勿在配置中写入密钥。
