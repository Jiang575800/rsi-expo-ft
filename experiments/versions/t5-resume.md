# 三卡 C 组续训至 300 局

现归入 [C5](../C_expo_base/C5_online_rl/README.md)。

任务 5 · 布丁入屉并关屉 · 续训 · [`t5-resume-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t5-resume-v1) · [下载源码 ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t5-resume-v1.zip) · [全部实验](README.md)

[EXPO 基座](base.md) · 原编号 29

**研究问题**　从第 180 局的磁盘断点继续训练，完整 EXPO 在后续 120 局中如何变化？

## 实验设计

- 从原三卡 C 组第 31,224 步的封存断点建立独立副本，调整回合预算与回放容量。
- 逐项核对磁盘张量，单独评估恢复后的 E180R，再于第 210、240、270 和 300 局评估。
- 沿用每局 3 次外层更新的结算方式，目标累计 870 次更新。

## 代码入口

| 文件 | 用途 |
| --- | --- |
| [`run300.py`](../C_expo_base/C5_online_rl/train/29_三卡续训/run300.py) | 检查原队列和三卡空闲状态并调度续训 |
| [`disk300.py`](../C_expo_base/C5_online_rl/train/29_三卡续训/disk300.py) | 逐张量核对恢复状态并记录 E180R |
| [`train300.py`](../C_expo_base/C5_online_rl/train/29_三卡续训/train300.py) | 扩展预算、训练循环与验收时点 |
| [`prepare300.py`](../C_expo_base/C5_online_rl/train/29_三卡续训/prepare300.py) | 校验并复制原三卡断点 |

## 备注与比较限制

- 原进程和磁盘恢复后的完整状态摘要不同。比较续训变化时应保留 E180R 作为独立起点。
- 磁盘恢复入口是 run300.py，早期 queue300.py 调用的是另一套恢复检查。
- 只使用三卡版的 `train180.py`。第 300 局主评 27/30，同一权重更换环境和动作种子后附测 22/30。见 [C5 结果说明](../C_expo_base/C5_online_rl/results/结果说明.md)。

## 版本与依赖

基于 [V4 `f868e44`](https://github.com/Jiang575800/rsi-expo-ft/tree/v4-base)。清单校验 107 份文件，导出时还原 `output/` 下的 102 条部署路径。具体范围以标签内的 [snapshot.json](https://github.com/Jiang575800/rsi-expo-ft/blob/t5-resume-v1/experiments/snapshot.json) 为准。

已包含[三卡 C 组训练版](https://github.com/Jiang575800/rsi-expo-ft/tree/t5-triple-v1)和生成训练循环所需的驱动。续训还要单独准备原始第 180 局断点。

请按实验准备相应的任务资产、示范、模型、回放或历史记录。公开版本不含权重、私有数据、密钥或完整作业回执。启动历史脚本前须核对路径、资源和原排期。

## 离线核验

先下载本页的源码 ZIP 并解压，再从解压后的仓库根目录运行。合集分支的同名命令会校验全部实验。建议使用 Python 3.12。第一条检查文件和配置，第二条可选，只导出到仓库外尚不存在的目录。

```sh
python3 -B experiments/snapshot.py
python3 -B experiments/snapshot.py --export ../t5-resume-v1-export
```

上述命令不会启动训练。若源码含 `__RSI_…__` 占位符，按[站点模板](https://github.com/Jiang575800/rsi-expo-ft/blob/t5-resume-v1/experiments/site.example.json)在仓库外填写标识，导出时追加 `--settings ../site.local.json`。请勿在配置中写入密钥。
