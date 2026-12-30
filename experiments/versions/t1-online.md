# 单卡三阶段在线强化学习

[B2](../B_language_relabel/B2_online_pipeline/README.md) · 在线试跑

任务 1 · 关屉后把黑碗放到柜顶 · 在线训练 · [`t1-online-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t1-online-v1) · [下载源码 ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t1-online-v1.zip) · [全部实验](README.md)

[事后语言重标注](relabel.md) · 原编号 09

本轮在固定时点询问教师。下一步 [12](t1-teacher.md) 改为每十步问一次，并在同一训练设置内比较局后监督开与关。

**研究问题**　教师参与采集后，学生能否通过在线更新独立完成关屉和放碗？

## 实验设计

- 前 10 个完整回合用于预热，此后按每 40 个有效步计算更新次数，统一在回合结束后学习。
- 未切令时在第 100、150 步询问教师。选中放碗后最多执行 50 步短令，主任务奖励保持不变。
- 训练前后在布局 20 至 24 上关闭教师，分别评测单独 VLA 和完整 EXPO。

## 代码入口

| 文件 | 用途 |
| --- | --- |
| [`run1.py`](../B_language_relabel/B2_online_pipeline/train/09_在线试跑/run1.py) | 初始化单卡学习器 |
| [`cycle.py`](../B_language_relabel/B2_online_pipeline/train/09_在线试跑/cycle.py) | 执行采集、轮末更新与留出评测 |
| [`optimize.py`](../B_language_relabel/B2_online_pipeline/train/09_在线试跑/optimize.py) | 联合更新模型并记录采样来源 |
| [`rules.py`](../B_language_relabel/B2_online_pipeline/train/09_在线试跑/rules.py) | 核验子目标动作区间 |

## 备注与比较限制

- 小规模留出评测用于检查学习流程，与 30 个布局的动态引导评测分开比较。

## 版本与依赖

基于 [V4 `f868e44`](https://github.com/Jiang575800/rsi-expo-ft/tree/v4-base)。清单校验 203 份文件，导出时重建 87 项基础配置包 `config.zip`，导出时还原 `output/` 下的 1 条部署路径。具体范围以标签内的 [snapshot.json](https://github.com/Jiang575800/rsi-expo-ft/blob/t1-online-v1/experiments/snapshot.json) 为准。

本版已包含来自[三阶段智能体与离线微调](https://github.com/Jiang575800/rsi-expo-ft/tree/t1-agent-v1)的复用代码，无需另行下载。

训练或评估需要相应的示范、任务资产、模型和回放。使用教师的流程还需要独立配置服务。公开版本不含权重、私有数据、密钥或完整作业回执。启动历史脚本前须核对路径、资源和原排期。

## 离线核验

先下载本页的源码 ZIP 并解压，再从解压后的仓库根目录运行。合集分支的同名命令会校验全部实验。建议使用 Python 3.12。第一条检查文件和配置，第二条可选，只导出到仓库外尚不存在的目录。

```sh
python3 -B experiments/snapshot.py
python3 -B experiments/snapshot.py --export ../t1-online-v1-export
```

上述命令不会启动训练。若源码含 `__RSI_…__` 占位符，按[站点模板](https://github.com/Jiang575800/rsi-expo-ft/blob/t1-online-v1/experiments/site.example.json)在仓库外填写标识，导出时追加 `--settings ../site.local.json`。请勿在配置中写入密钥。
