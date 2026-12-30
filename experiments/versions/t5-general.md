# EXPO 基座的长短目标对照

任务 5 · 布丁入屉并关屉 · 泛化评估 · [`t5-general-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t5-general-v1) · [下载源码 ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t5-general-v1.zip) · [全部实验](README.md)

[EXPO 基座](base.md) · 原编号 24

**研究问题**　从入屉延长到入屉并关屉后，在线行为克隆对策略表现的影响是否改变？

## 实验设计

- 用同一批 30 条示范，分别截到首次入屉的 5S 和首次同时满足入屉与关屉的 5L。
- 共享 SFT 起点，每种目标单独预热，再比较冻结 VLA、仅示范监督和混合监督。
- 按目标核对终局条件，并用权重替换和跨目标评估检查组件差异。

## 代码入口

| 文件 | 用途 |
| --- | --- |
| [`queue5.py`](../history/EXPO基座泛化-20261226/queue5.py) | 调度长短目标的预热、训练与评估 |
| [`prepare5.py`](../history/EXPO基座泛化-20261226/prepare5.py) | 根据仿真状态切分原示范 |
| [`learner_patch.py`](../history/EXPO基座泛化-20261226/learner_patch.py) | 配置三种 VLA 更新方式 |
| [`audit5.py`](../history/EXPO基座泛化-20261226/audit5.py) | 核验终止判据和评估配对 |

## 备注与比较限制

- 5S 和 5L 表示任务目标。短目标不要求关屉，两者成功率应按各自判据解释。

## 版本与依赖

基于 [V4 `f868e44`](https://github.com/Jiang575800/rsi-expo-ft/tree/v4-base)。清单校验 96 份文件，导出时还原 `output/` 下的 78 条部署路径。具体范围以标签内的 [snapshot.json](https://github.com/Jiang575800/rsi-expo-ft/blob/t5-general-v1/experiments/snapshot.json) 为准。

请按实验准备相应的任务资产、示范、模型、回放或历史记录。公开版本不含权重、私有数据、密钥或完整作业回执。启动历史脚本前须核对路径、资源和原排期。

## 离线核验

先下载本页的源码 ZIP 并解压，再从解压后的仓库根目录运行。合集分支的同名命令会校验全部实验。建议使用 Python 3.12。第一条检查文件和配置，第二条可选，只导出到仓库外尚不存在的目录。

```sh
python3 -B experiments/snapshot.py
python3 -B experiments/snapshot.py --export ../t5-general-v1-export
```

上述命令不会启动训练。若源码含 `__RSI_…__` 占位符，按[站点模板](https://github.com/Jiang575800/rsi-expo-ft/blob/t5-general-v1/experiments/site.example.json)在仓库外填写标识，导出时追加 `--settings ../site.local.json`。请勿在配置中写入密钥。
