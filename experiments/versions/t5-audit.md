# 双关基线与冻结策略对照审计

[C1](../C_expo_base/C1_replay_bc/README.md) · 数据审计

任务 5 · 布丁入屉并关屉 · 审计 · [`t5-audit-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t5-audit-v1) · [下载源码 ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t5-audit-v1.zip) · [全部实验](README.md)

[EXPO 基座](base.md) · 原编号 16

历史参照。旧组按有效环境步结算，冻结对照还固定了温度参数。后续 [27](t5-triple.md) 改为按回合更新，批量、随机种子和温度设置也不同。

**研究问题**　关闭在线引导和事后重标注后，更新 VLA 与冻结 VLA 的差异出现在哪个阶段？

## 实验设计

- 对齐两组各 180 局的训练初态，分段统计成功、超时和更新耗时。
- 按留出初态 20–49 配对比较入屉、关屉和整任务表现。
- 重建回放起点，核对成功动作在行为克隆批次中被抽到的次数。

## 代码入口

| 文件 | 用途 |
| --- | --- |
| [`复算双关.py`](../C_expo_base/C1_replay_bc/analysis/16_历史审计/复算双关.py) | 比较训练过程和留出初态 |
| [`重建抽样.py`](../C_expo_base/C1_replay_bc/analysis/16_历史审计/重建抽样.py) | 重建回放起点与采样次数 |
| [`复演成功轨迹.py`](../C_expo_base/C1_replay_bc/analysis/16_历史审计/复演成功轨迹.py) | 逐步核对原动作和本体状态 |
| [`固定回放对照.py`](../C_expo_base/C1_replay_bc/analysis/16_历史审计/固定回放对照.py) | 生成后续离线对照索引 |

## 备注与比较限制

- 双关指关闭两种教师机制。是否更新 VLA 是独立的实验条件。
- 复算依赖原始逐局记录、采样状态和证据清单。

## 版本与依赖

基于 [V4 `f868e44`](https://github.com/Jiang575800/rsi-expo-ft/tree/v4-base)。清单校验 84 份文件，导出时还原 `output/` 下的 78 条部署路径。具体范围以标签内的 [snapshot.json](https://github.com/Jiang575800/rsi-expo-ft/blob/t5-audit-v1/experiments/snapshot.json) 为准。

请按实验准备相应的任务资产、示范、模型、回放或历史记录。公开版本不含权重、私有数据、密钥或完整作业回执。启动历史脚本前须核对路径、资源和原排期。

## 离线核验

先下载本页的源码 ZIP 并解压，再从解压后的仓库根目录运行。合集分支的同名命令会校验全部实验。建议使用 Python 3.12。第一条检查文件和配置，第二条可选，只导出到仓库外尚不存在的目录。

```sh
python3 -B experiments/snapshot.py
python3 -B experiments/snapshot.py --export ../t5-audit-v1-export
```

上述命令不会启动训练。若源码含 `__RSI_…__` 占位符，按[站点模板](https://github.com/Jiang575800/rsi-expo-ft/blob/t5-audit-v1/experiments/site.example.json)在仓库外填写标识，导出时追加 `--settings ../site.local.json`。请勿在配置中写入密钥。
