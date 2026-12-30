# 每 10 步动态选令

任务 1 · 关屉后把黑碗放到柜顶 · 在线训练 · [`t1-dynamic-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t1-dynamic-v1) · [下载源码 ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t1-dynamic-v1.zip) · [全部实验](README.md)

**研究问题**　允许教师多次调整指令后，训练得到的策略能否在没有教师时完成任务？

## 实验设计

- 训练中每 10 个控制步在主令、关屉和放碗之间重新选择，每 5 步重规划动作。
- 完成 64 次联合更新后关闭教师，按 30 个留出布局和两个动作种子分别评测单独 VLA 和完整 EXPO。

## 代码入口

| 文件 | 用途 |
| --- | --- |
| [`run1.py`](../history/任务1每10步动态引导-20261229/run1.py) | 初始化单卡动态引导实验 |
| [`dispatch.py`](../history/任务1每10步动态引导-20261229/dispatch.py) | 控制询问频率并核对选令顺序 |
| [`cycle.py`](../history/任务1每10步动态引导-20261229/cycle.py) | 执行采集与撤教师评测 |
| [`compare.py`](../history/任务1每10步动态引导-20261229/compare.py) | 按布局汇总配对结果 |

## 备注与比较限制

- 此版使用单卡入口。选令时机由调度规则决定，实际切换需有对应的教师决定。

## 版本与依赖

基于 [V4 `f868e44`](https://github.com/Jiang575800/rsi-expo-ft/tree/v4-base)。清单校验 229 份文件，导出时重建 87 项基础配置包 `config.zip`，导出时还原 `output/` 下的 1 条部署路径。具体范围以标签内的 [snapshot.json](https://github.com/Jiang575800/rsi-expo-ft/blob/t1-dynamic-v1/experiments/snapshot.json) 为准。

本版已包含来自[单卡三阶段在线强化学习](https://github.com/Jiang575800/rsi-expo-ft/tree/t1-online-v1)的复用代码，无需另行下载。

训练或评估需要相应的示范、任务资产、模型和回放。使用教师的流程还需要独立配置服务。公开版本不含权重、私有数据、密钥或完整作业回执。启动历史脚本前须核对路径、资源和原排期。

## 离线核验

先下载本页的源码 ZIP 并解压，再从解压后的仓库根目录运行。合集分支的同名命令会校验全部实验。建议使用 Python 3.12。第一条检查文件和配置，第二条可选，只导出到仓库外尚不存在的目录。

```sh
python3 -B experiments/snapshot.py
python3 -B experiments/snapshot.py --export ../t1-dynamic-v1-export
```

上述命令不会启动训练。若源码含 `__RSI_…__` 占位符，按[站点模板](https://github.com/Jiang575800/rsi-expo-ft/blob/t1-dynamic-v1/experiments/site.example.json)在仓库外填写标识，导出时追加 `--settings ../site.local.json`。请勿在配置中写入密钥。
