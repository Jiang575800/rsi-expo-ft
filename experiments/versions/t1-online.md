# 单卡三阶段在线强化学习

[B2](../B_language_relabel/B2_online_pipeline/README.md) · 在线试跑

任务 1 · 关屉后把黑碗放到柜顶 · 在线训练 · [B2-v1.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/B2-v1.0) · [全部实验](README.md)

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

基于 [V4](https://github.com/Jiang575800/rsi-expo-ft/tree/v4-base)。现在由对应研究版本提供源码和配置。

本版已包含来自[三阶段智能体与离线微调](t1-agent.md)的复用代码，无需另行下载。

训练或评估需要相应的示范、任务资产、模型和回放。使用教师的流程还需要独立配置服务。公开版本不含权重、私有数据、密钥或完整作业回执。启动历史脚本前须核对路径、资源和原排期。

## 离线核验

下载 [B2-v1.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/B2-v1.0) 的源码包，或使用主分支。下列命令核对并导出包含旧 09 的完整 B2 实验。

使用 Python 3.12，导出目录需在仓库外且尚不存在。

```sh
python3 -B experiments/snapshot.py --experiment B2
python3 -B experiments/snapshot.py --experiment B2 --export ../B2-v1.0-export
```

命令不会启动训练。环境依赖和站点设置请看[导出说明](../README.md)。
