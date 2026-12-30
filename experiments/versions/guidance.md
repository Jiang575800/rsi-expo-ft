# 一 · 在线引导能否帮机器人完成眼前这一局？

机器人已经推过抽屉，接下来要放碗。给它一条更短的提示，可能帮它转向碗，也可能让它在抽屉还有缝时就松手。**成功要求抽屉关好、碗也放上柜顶。只碰到碗不算成功。**

这条路线冻结模型参数。研究的是执行时换指令的作用，当前回合结束后不靠这些提示更新模型。

## 从识别停滞到识别阶段

1. **01 先问提醒能不能救场。** 恢复同一个已经关屉、迟迟不去放碗的现场。一支继续听整条指令，另一支临时听放碗提示。先看是否更快触碗，再看最终是否两个条件都满足。这里特意挑出停滞现场，无法代表全部布局。
2. **02 再让教师自己决定。** 在少数预定时刻给教师看相机画面。比较全程主令、借用另一布局的提示时刻、按本局画面提示。借用时刻可以检验看到本局画面究竟有多少作用。没有触发的局也计入。
3. **03 暂时绕开看图这一步。** 直接读仿真器里的抽屉状态，比较等到停滞再提醒、继续等待和第一次连续关稳就提醒。这里用来选规则。
4. **04 换一批随机动作验证规则。** 保留同一批布局，使用筛查之外的动作种子。再到其他任务检查第一阶段完成后能否立即换令。例如布丁已经进抽屉时，夹爪可能还在抽屉里。每个任务保留自己的成功条件。
5. **07 从仿真状态回到相机。** 每五步观察刚过去的相机画面，第一次判断关闭后提示放碗。用相同的布局和动作种子对照主令、仿真判定和视觉判定。单独统计过早切换、错过机会和净成功数。

这五项把两个问题拆开。04 检查在已知切换时机时，换令有没有用。07 检查只靠相机能否抓住这个时机。要知道拿掉教师后能否自己完成，需要转到第二条路线。

| 旧编号与代码说明 | 在这条路线中的作用 | 固定版本 |
| --- | --- | --- |
| [01 停滞现场复判](t1-review.md) | 比较同一现场继续主令与临时提示。 | [`t1-review-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t1-review-v1) · [ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t1-review-v1.zip) |
| [02 单卡稀疏语言引导](t1-guide.md) | 让画面决定是否提醒。 | [`t1-guide-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t1-guide-v1) · [ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t1-guide-v1.zip) |
| [03 关屉后的介入时机](t1-timing.md) | 筛选提示时机。 | [`t1-timing-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t1-timing-v1) · [ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t1-timing-v1.zip) |
| [04 阶段切换的跨任务检验](t1-stage.md) | 在不同动作种子和任务上复验。 | [`t1-stage-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t1-stage-v1) · [ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t1-stage-v1.zip) |
| [07 逐次视觉判断关屉](t1-drawer.md) | 用可见画面替代仿真状态。 | [`t1-drawer-v1`](https://github.com/Jiang575800/rsi-expo-ft/tree/t1-drawer-v1) · [ZIP](https://github.com/Jiang575800/rsi-expo-ft/archive/refs/tags/t1-drawer-v1.zip) |

[返回研究目录](README.md) · [下一条 · 事后语言重标注](relabel.md) · [部署与校验](../README.md)
