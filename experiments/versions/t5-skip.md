# 单块五步跳过复演

现归入 [C1.2](../C_expo_base/C1_vla/C1.2_action_quality/README.md)。

任务 5 · 布丁入屉并关屉 · 开环复演 · [C1-v2.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/C1-v2.0) · [全部实验](README.md)

[EXPO 基座](base.md) · 原编号 19

这是开环复演。删除五步后，机械臂仍照旧执行余下动作。[20](t5-branch.md) 让它根据新画面重新调整。

**研究问题**　从成功轨迹中去掉一段五步动作后，余下的原动作能否完成任务？

## 实验设计

- 每个分支独立重置仿真环境，先复演完整轨迹，再逐个跳过指定的五步块。
- 按真实动作位置追踪重叠的行为克隆标签，并在同一局内筛选复查对象。

## 代码入口

| 文件 | 用途 |
| --- | --- |
| [`五步跳过复演.py`](../C_expo_base/C1_vla/C1.2_action_quality/evaluation/19_开环复演/五步跳过复演.py) | 执行完整轨迹及独立跳步分支 |
| [`复算动作暴露.py`](../C_expo_base/C1_vla/C1.2_action_quality/evaluation/19_开环复演/复算动作暴露.py) | 统计受影响的监督位置 |
| [`筛查优先级.py`](../C_expo_base/C1_vla/C1.2_action_quality/evaluation/19_开环复演/筛查优先级.py) | 生成同局对照候选 |

## 备注与比较限制

- 跳过后继续执行原动作序列。策略能否根据新状态调整动作，需另做闭环分支评估。

## 版本与依赖

基于 [V4](https://github.com/Jiang575800/rsi-expo-ft/tree/v4-base)。现在由对应研究版本提供源码和配置。

请按实验准备相应的任务资产、示范、模型、回放或历史记录。公开版本不含权重、私有数据、密钥或完整作业回执。启动历史脚本前须核对路径、资源和原排期。

## 离线核验

下载 [C1-v2.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/C1-v2.0) 的源码包，或使用主分支。下列命令核对并导出包含旧 19 的完整 C1.2 实验。

使用 Python 3.12，导出目录需在仓库外且尚不存在。

```sh
python3 -B experiments/snapshot.py --experiment C1.2
python3 -B experiments/snapshot.py --experiment C1.2 --export ../C1.2-export
```

命令不会启动训练。环境依赖和站点设置请看[导出说明](../README.md)。
