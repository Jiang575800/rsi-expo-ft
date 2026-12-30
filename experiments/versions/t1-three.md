# 三卡分片在线强化学习

任务 1 · 关屉后把黑碗放到柜顶 · 在线训练 · [`t1-three-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t1-three-v1) · [下载源码 ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t1-three-v1.zip) · [全部实验](README.md)

**研究问题**　从同一混合 SFT 权重重新初始化后，三卡分片能否执行完整的在线采集与联合更新流程？

## 实验设计

- 按张量核对重建后的混合 SFT 参数，以三卡参数分片运行一个学习器。
- 保持第 100、150 步的选令时机和 10 局预热，更新时使用全局批量 6、子批量 2 和 UTD 20。

## 代码入口

| 文件 | 用途 |
| --- | --- |
| [`pipeline.py`](../history/任务1三卡在线RL-20261229/pipeline.py) | 协调环境准备、训练和教师服务 |
| [`prepare.py`](../history/任务1三卡在线RL-20261229/prepare.py) | 重建混合 SFT 权重并核验资产 |
| [`run1.py`](../history/任务1三卡在线RL-20261229/run1.py) | 配置三卡分片与优化参数 |
| [`cycle.py`](../history/任务1三卡在线RL-20261229/cycle.py) | 执行交互和轮末学习 |

## 备注与比较限制

- 三张卡共同训练同一个模型。动态教师复测中的三张卡分别运行独立分支，资源使用方式不同。

## 版本与依赖

基于 [V4 `f868e44`](https://github.com/Jiang575800/rsi-expo-ft/tree/v4-base)。清单校验 208 份文件，导出时重建 87 项基础配置包 `config.zip`，导出时还原 `output/` 下的 1 条部署路径。具体范围以标签内的 [snapshot.json](https://github.com/Jiang575800/rsi-expo-ft/blob/t1-three-v1/experiments/snapshot.json) 为准。

本版已包含来自[三阶段智能体与离线微调](https://github.com/Jiang575800/rsi-expo-ft/tree/t1-agent-v1)的复用代码，无需另行下载。

训练或评估需要相应的示范、任务资产、模型和回放。使用教师的流程还需要独立配置服务。公开版本不含权重、私有数据、密钥或完整作业回执。启动历史脚本前须核对路径、资源和原排期。

## 离线核验

先下载本页的源码 ZIP 并解压，再从解压后的仓库根目录运行。合集分支的同名命令会校验全部实验。建议使用 Python 3.12。第一条检查文件和配置，第二条可选，只导出到仓库外尚不存在的目录。

```sh
python3 -B experiments/snapshot.py
python3 -B experiments/snapshot.py --export ../t1-three-v1-export
```

上述命令不会启动训练。若源码含 `__RSI_…__` 占位符，按[站点模板](https://github.com/Jiang575800/rsi-expo-ft/blob/t1-three-v1/experiments/site.example.json)在仓库外填写标识，导出时追加 `--settings ../site.local.json`。请勿在配置中写入密钥。
