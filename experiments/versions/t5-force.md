# FORCE 候选动作重标

现归入 [C3](../C_expo_base/C3_q_relabel/README.md)。

任务 5 · 布丁入屉并关屉 · 动作重标 · [`t5-force-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t5-force-v1) · [下载源码 ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t5-force-v1.zip) · [全部实验](README.md)

[EXPO 基座](base.md) · 原编号 23

**研究问题**　在固定成功回放中，替换部分动作标签是否优于保留或屏蔽这些标签？

## 实验设计

- 在成功局的五步边界用冻结 SFT 重新生成 4 个候选，核对候选起点与原回放状态。
- 候选均分高于原动作 Q 值时，比较按 Q 加权抽样、打乱权重、选最高分和屏蔽。
- 仅对同起点十步窗口的前五步调整监督，保留其余位置的原标签。

## 代码入口

| 文件 | 用途 |
| --- | --- |
| [`ftrain.py`](../C_expo_base/C3_q_relabel/train/23_FORCE/ftrain.py) | 加载固定池并执行各组训练 |
| [`fcandidate.py`](../C_expo_base/C3_q_relabel/train/23_FORCE/fcandidate.py) | 生成和核验同状态候选 |
| [`floss.py`](../C_expo_base/C3_q_relabel/train/23_FORCE/floss.py) | 构造替换标签及逐动作损失 |
| [`fbranch.py`](../C_expo_base/C3_q_relabel/train/23_FORCE/fbranch.py) | 在环境中比较候选动作分支 |

## 备注与比较限制

- 重标只用于行为克隆损失，环境转移和原始奖励保持不变。
- U 组重排候选权重，与后续直接按均匀概率复算的实现有区别。
- 导出时保留固定池清单和闭环分支清单。Q 目录同时放入固定池的 metrics.py、fixed_bc.py 和 plan.json，供脚本按原路径核验。

## 版本与依赖

基于 [V4 `f868e44`](https://github.com/Jiang575800/rsi-expo-ft/tree/v4-base)。清单校验 150 份文件，导出时还原 `output/` 下的 153 条部署路径。具体范围以标签内的 [snapshot.json](https://github.com/Jiang575800/rsi-expo-ft/blob/t5-force-v1/experiments/snapshot.json) 为准。

本版已包含来自[冻结 Q 评分与监督筛选](https://github.com/Jiang575800/rsi-expo-ft/tree/t5-q-v1)的复用代码，无需另行下载。

请按实验准备相应的任务资产、示范、模型、回放或历史记录。公开版本不含权重、私有数据、密钥或完整作业回执。启动历史脚本前须核对路径、资源和原排期。

## 离线核验

先下载本页的源码 ZIP 并解压，再从解压后的仓库根目录运行。合集分支的同名命令会校验全部实验。建议使用 Python 3.12。第一条检查文件和配置，第二条可选，只导出到仓库外尚不存在的目录。

```sh
python3 -B experiments/snapshot.py
python3 -B experiments/snapshot.py --export ../t5-force-v1-export
```

上述命令不会启动训练。若源码含 `__RSI_…__` 占位符，按[站点模板](https://github.com/Jiang575800/rsi-expo-ft/blob/t5-force-v1/experiments/site.example.json)在仓库外填写标识，导出时追加 `--settings ../site.local.json`。请勿在配置中写入密钥。
