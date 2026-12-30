# 双卡在线强化学习旧版

[C5](../C_expo_base/C5_online_rl/README.md) · 历史对照

任务 5 · 布丁入屉并关屉 · 在线训练 · [`t5-dual-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t5-dual-v1) · [下载源码 ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t5-dual-v1.zip) · [全部实验](README.md)

[EXPO 基座](base.md) · 原编号 26

**研究问题**　延长在线交互后，冻结 VLA、原始混合监督和仅示范监督的表现如何变化？

## 实验设计

- 三组计划各训练 180 局，含 10 局预热。每累计 40 个有效环境步产生一次外层更新，在局末执行并保留余数。
- 全局批量为 65，UTD 为 20。分别评估首候选 VLA 与完整 EXPO。

## 代码入口

| 文件 | 用途 |
| --- | --- |
| [`train180.py`](../C_expo_base/C5_online_rl/train/26_双卡历史对照/train180.py) | 定义旧版训练和分阶段评估 |
| [`queue180.py`](../C_expo_base/C5_online_rl/train/26_双卡历史对照/queue180.py) | 按组串行调度双卡训练 |
| [`accept180.py`](../C_expo_base/C5_online_rl/train/26_双卡历史对照/accept180.py) | 核对训练计数、断点和评估记录 |

## 备注与比较限制

- 180 局是原定预算。冻结组采集到第 85 局后停止，留下第 60 局评估。
- 本版与三卡 C 组入口同名，更新节奏和依赖的驱动不同。

## 版本与依赖

基于 [V4 `f868e44`](https://github.com/Jiang575800/rsi-expo-ft/tree/v4-base)。清单校验 99 份文件，导出时还原 `output/` 下的 98 条部署路径。具体范围以标签内的 [snapshot.json](https://github.com/Jiang575800/rsi-expo-ft/blob/t5-dual-v1/experiments/snapshot.json) 为准。

请按实验准备相应的任务资产、示范、模型、回放或历史记录。公开版本不含权重、私有数据、密钥或完整作业回执。启动历史脚本前须核对路径、资源和原排期。

## 离线核验

先下载本页的源码 ZIP 并解压，再从解压后的仓库根目录运行。合集分支的同名命令会校验全部实验。建议使用 Python 3.12。第一条检查文件和配置，第二条可选，只导出到仓库外尚不存在的目录。

```sh
python3 -B experiments/snapshot.py
python3 -B experiments/snapshot.py --export ../t5-dual-v1-export
```

上述命令不会启动训练。若源码含 `__RSI_…__` 占位符，按[站点模板](https://github.com/Jiang575800/rsi-expo-ft/blob/t5-dual-v1/experiments/site.example.json)在仓库外填写标识，导出时追加 `--settings ../site.local.json`。请勿在配置中写入密钥。
