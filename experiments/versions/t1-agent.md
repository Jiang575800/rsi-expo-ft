# 三阶段智能体与离线微调

[B2](../B_language_relabel/B2_online_pipeline/README.md) · 离线试跑

任务 1 · 关屉后把黑碗放到柜顶 · 微调 · [`t1-agent-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t1-agent-v1) · [下载源码 ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t1-agent-v1.zip) · [全部实验](README.md)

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

基于 [V4 `f868e44`](https://github.com/Jiang575800/rsi-expo-ft/tree/v4-base)。清单校验 188 份文件，导出时重建 87 项基础配置包 `config.zip`，导出时还原 `output/` 下的 1 条部署路径。具体范围以标签内的 [snapshot.json](https://github.com/Jiang575800/rsi-expo-ft/blob/t1-agent-v1/experiments/snapshot.json) 为准。

本版已包含来自[事后语言重标注先导](https://github.com/Jiang575800/rsi-expo-ft/tree/t1-hindsight-v1)、[逐次视觉判断关屉](https://github.com/Jiang575800/rsi-expo-ft/tree/t1-drawer-v1)的复用代码，无需另行下载。

训练或评估需要相应的示范、任务资产、模型和回放。使用教师的流程还需要独立配置服务。公开版本不含权重、私有数据、密钥或完整作业回执。启动历史脚本前须核对路径、资源和原排期。

## 离线核验

先下载本页的源码 ZIP 并解压，再从解压后的仓库根目录运行。合集分支的同名命令会校验全部实验。建议使用 Python 3.12。第一条检查文件和配置，第二条可选，只导出到仓库外尚不存在的目录。

```sh
python3 -B experiments/snapshot.py
python3 -B experiments/snapshot.py --export ../t1-agent-v1-export
```

上述命令不会启动训练。若源码含 `__RSI_…__` 占位符，按[站点模板](https://github.com/Jiang575800/rsi-expo-ft/blob/t1-agent-v1/experiments/site.example.json)在仓库外填写标识，导出时追加 `--settings ../site.local.json`。请勿在配置中写入密钥。
