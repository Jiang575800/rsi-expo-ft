# 成功轨迹的分段动作质量

现归入 [C1.2](../C_expo_base/C1_vla/C1.2_action_quality/README.md)。

任务 5 · 布丁入屉并关屉 · 分析 · [C1-v2.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/C1-v2.0) · [全部实验](README.md)

[EXPO 基座](base.md) · 原编号 18

**研究问题**　成功局中哪些动作阶段耗时较长，又有多少训练窗口反复覆盖这些阶段？

## 实验设计

- 从静置后的物体位置出发，逐步复演手、布丁和抽屉的运动。
- 末端距布丁中心不超过 40 毫米记为接近，布丁连续 5 帧升高至少 20 毫米时取首帧为提起时刻。
- 对照前 264 次更新的抽样记录，分别统计近物阶段的窗口起点与完整十步窗口。

## 代码入口

| 文件 | 用途 |
| --- | --- |
| [`分段复算.py`](../C_expo_base/C1_vla/C1.2_action_quality/analysis/18_动作分段/分段复算.py) | 划分运动阶段并检查阈值敏感性 |
| [`复演布丁位置.py`](../C_expo_base/C1_vla/C1.2_action_quality/analysis/18_动作分段/复演布丁位置.py) | 提取逐步位姿和夹爪观测 |

## 备注与比较限制

- 同一窗口可以反复被抽到。耗时和采样次数只能帮助定位待复查的动作。

## 版本与依赖

基于 [V4](https://github.com/Jiang575800/rsi-expo-ft/tree/v4-base)。现在由对应研究版本提供源码和配置。

请按实验准备相应的任务资产、示范、模型、回放或历史记录。公开版本不含权重、私有数据、密钥或完整作业回执。启动历史脚本前须核对路径、资源和原排期。

## 离线核验

下载 [C1-v2.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/C1-v2.0) 的源码包，或使用主分支。下列命令核对并导出包含旧 18 的完整 C1.2 实验。

使用 Python 3.12，导出目录需在仓库外且尚不存在。

```sh
python3 -B experiments/snapshot.py --experiment C1.2
python3 -B experiments/snapshot.py --experiment C1.2 --export ../C1.2-export
```

命令不会启动训练。环境依赖和站点设置请看[导出说明](../README.md)。
