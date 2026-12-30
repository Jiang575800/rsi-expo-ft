# 三阶段智能体与离线微调

[B2](../B_language_relabel/B2_online_pipeline/README.md) · 离线试跑

任务 1 · 关屉后把黑碗放到柜顶 · 微调 · [B2-v1.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/B2-v1.0) · [全部实验](README.md)

[事后语言重标注](relabel.md) · 原编号 08

本轮先收集并封存轨迹，只用成功局中通过核验的片段做离线微调。下一步 [09](t1-online.md) 从混合 SFT 重新起步，加入环境交互与在线更新。

**研究问题**　任务规划、实时选令和事后标注能否协同产生可用于微调的动作片段？

## 实验设计

- 规划端核对关屉与放碗的执行顺序，在线端只根据已发生的观测选令。
- 局后标注端只看语言菜单和图像，隐藏在线决策与成败。物理校验只接受有依据的区间。
- 使用核准窗口进行 5 次 LoRA 更新，再撤去教师做配对评测。

## 代码入口

| 文件 | 用途 |
| --- | --- |
| [`agents.py`](../B_language_relabel/B2_online_pipeline/train/08_离线试跑/agents.py) | 定义三个独立上下文和工具接口 |
| [`live.py`](../B_language_relabel/B2_online_pipeline/train/08_离线试跑/live.py) | 根据当前观测选令 |
| [`label.py`](../B_language_relabel/B2_online_pipeline/train/08_离线试跑/label.py) | 独立复核局后事件区间 |
| [`learn.py`](../B_language_relabel/B2_online_pipeline/train/08_离线试跑/learn.py) | 取窗、微调和撤教师评测 |

## 备注与比较限制

- 先封存采集轨迹再微调。校验失败的区间直接拒绝，不用仿真真值补写标签。

## 版本与依赖

基于 [V4](https://github.com/Jiang575800/rsi-expo-ft/tree/v4-base)。现在由对应研究版本提供源码和配置。

本版已包含来自[事后语言重标注先导](t1-hindsight.md)、[逐次视觉判断关屉](t1-drawer.md)的复用代码，无需另行下载。

训练或评估需要相应的示范、任务资产、模型和回放。使用教师的流程还需要独立配置服务。公开版本不含权重、私有数据、密钥或完整作业回执。启动历史脚本前须核对路径、资源和原排期。

## 离线核验

下载 [B2-v1.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/B2-v1.0) 的源码包，或使用主分支。下列命令核对并导出包含旧 08 的完整 B2 实验。

使用 Python 3.12，导出目录需在仓库外且尚不存在。

```sh
python3 -B experiments/snapshot.py --experiment B2
python3 -B experiments/snapshot.py --experiment B2 --export ../B2-v1.0-export
```

命令不会启动训练。环境依赖和站点设置请看[导出说明](../README.md)。
