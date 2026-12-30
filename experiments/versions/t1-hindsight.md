# 事后语言重标注先导

现归入 [B1](../B_language_relabel/B1_fixed_replay/README.md)。

任务 1 · 关屉后把黑碗放到柜顶 · 微调 · [`t1-hindsight-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t1-hindsight-v1) · [下载源码 ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t1-hindsight-v1.zip) · [全部实验](README.md)

[事后语言重标注](relabel.md) · 原编号 05

[06 扩样复验](t1-scale.md)已包含本阶段全部清单文件。需要复现最早的设置时，可单独查看这里的固定版本。

**研究问题**　对同一段放碗动作改用子任务指令训练，能否提高撤去教师后的整任务成功率？

## 实验设计

- 从 13 个训练回合中核验 65 个放碗窗口，比较辅助权重为零、保留主令、改用放碗指令三种训练条件。
- 每组更新 65 次，每批使用 6 个专家窗口和 2 个辅助窗口。对三个训练种子分别评测 30 个留出布局和五个动作种子。

## 代码入口

| 文件 | 用途 |
| --- | --- |
| [`pilot.py`](../B_language_relabel/B1_fixed_replay/train/语言重标注/pilot.py) | 复演轨迹并训练三组模型 |
| [`audit.py`](../B_language_relabel/B1_fixed_replay/train/语言重标注/audit.py) | 回溯任务阶段并提取窗口 |
| [`compare.py`](../B_language_relabel/B1_fixed_replay/train/语言重标注/compare.py) | 核对评测条件和逐局差异 |

## 备注与比较限制

- 重标组只更换监督语言，保留原动作。评测全程使用主令，按训练种子、布局和动作种子配对。

## 版本与依赖

基于 [V4 `f868e44`](https://github.com/Jiang575800/rsi-expo-ft/tree/v4-base)。清单校验 121 份文件，导出时重建 87 项基础配置包 `config.zip`。具体范围以标签内的 [snapshot.json](https://github.com/Jiang575800/rsi-expo-ft/blob/t1-hindsight-v1/experiments/snapshot.json) 为准。

训练或评估需要相应的示范、任务资产、模型和回放。使用教师的流程还需要独立配置服务。公开版本不含权重、私有数据、密钥或完整作业回执。启动历史脚本前须核对路径、资源和原排期。

## 离线核验

先下载本页的源码 ZIP 并解压，再从解压后的仓库根目录运行。合集分支的同名命令会校验全部实验。建议使用 Python 3.12。第一条检查文件和配置，第二条可选，只导出到仓库外尚不存在的目录。

```sh
python3 -B experiments/snapshot.py
python3 -B experiments/snapshot.py --export ../t1-hindsight-v1-export
```

上述命令不会启动训练。若源码含 `__RSI_…__` 占位符，按[站点模板](https://github.com/Jiang575800/rsi-expo-ft/blob/t1-hindsight-v1/experiments/site.example.json)在仓库外填写标识，导出时追加 `--settings ../site.local.json`。请勿在配置中写入密钥。
