# 事后重标注扩样

现归入 [B1](../B_language_relabel/B1_fixed_replay/README.md)。

任务 1 · 关屉后把黑碗放到柜顶 · 扩样 · [`t1-scale-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t1-scale-v1) · [下载源码 ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t1-scale-v1.zip) · [全部实验](README.md)

[事后语言重标注](relabel.md) · 原编号 06

本页合并阅读 05 和 06。[05 先导](t1-hindsight.md)先在同一组动作上换语言，06 保留先导代码，并在独立采集池复验。下载 06 即可获得两阶段的代码。

**研究问题**　放碗短令带来的变化能否在独立采集池和更多训练种子上重现？

## 实验设计

- 先在同一批轨迹上控制选窗数量，再按固定训练初态配额构造三个独立采集池。
- 每池比较小样本与大样本下的原始标签和重标标签，使用五个训练种子和五个评测种子。
- 按布局重采样，分别检查每个采集池和每个训练种子的平均差异。

## 代码入口

| 文件 | 用途 |
| --- | --- |
| [`scale.py`](../B_language_relabel/B1_fixed_replay/train/语言重标注/relabel1227/scale.py) | 组织扩样训练和评测 |
| [`protocol.py`](../B_language_relabel/B1_fixed_replay/train/语言重标注/relabel1227/protocol.py) | 固定轨迹准入、配额和选窗规则 |
| [`harvest.py`](../B_language_relabel/B1_fixed_replay/train/语言重标注/relabel1227/harvest.py) | 按初态分层采集并抽样 |
| [`report.py`](../B_language_relabel/B1_fixed_replay/train/语言重标注/relabel1227/report.py) | 验收完整配对并比较样本量效应 |

## 备注与比较限制

- 沿用先导训练实现。检查输入时还需要首轮验收文件和窗口清单，训练初态与留出布局分开。

## 版本与依赖

基于 [V4 `f868e44`](https://github.com/Jiang575800/rsi-expo-ft/tree/v4-base)。清单校验 140 份文件，导出时重建 87 项基础配置包 `config.zip`。具体范围以标签内的 [snapshot.json](https://github.com/Jiang575800/rsi-expo-ft/blob/t1-scale-v1/experiments/snapshot.json) 为准。

本版已包含来自[事后语言重标注先导](https://github.com/Jiang575800/rsi-expo-ft/tree/t1-hindsight-v1)的复用代码，无需另行下载。

训练或评估需要相应的示范、任务资产、模型和回放。使用教师的流程还需要独立配置服务。公开版本不含权重、私有数据、密钥或完整作业回执。启动历史脚本前须核对路径、资源和原排期。

## 离线核验

先下载本页的源码 ZIP 并解压，再从解压后的仓库根目录运行。合集分支的同名命令会校验全部实验。建议使用 Python 3.12。第一条检查文件和配置，第二条可选，只导出到仓库外尚不存在的目录。

```sh
python3 -B experiments/snapshot.py
python3 -B experiments/snapshot.py --export ../t1-scale-v1-export
```

上述命令不会启动训练。若源码含 `__RSI_…__` 占位符，按[站点模板](https://github.com/Jiang575800/rsi-expo-ft/blob/t1-scale-v1/experiments/site.example.json)在仓库外填写标识，导出时追加 `--settings ../site.local.json`。请勿在配置中写入密钥。
