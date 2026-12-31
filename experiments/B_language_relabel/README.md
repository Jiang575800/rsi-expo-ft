# B　事后语言重标注

只用 B1 判断语言重标注本身的作用。B2 记录从选令、局后审核到更新和撤教师评测的联调过程。

| 实验 | 用途与结果 | 版本 |
| --- | --- | --- |
| [B1　固定动作下的语言重标注](B1_fixed_replay/README.md) | 相同动作只换语言标签，52 条组从 52.13% 升至 58.13%，15 组配对均提高。 | [B1-v1.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/B1-v1.0) |
| [B2　全链路联调（仅检查流程）](B2_online_pipeline/README.md) | 选令、回放、联合更新和撤教师评测均已跑通。不能用这组结果验证或否定重标注模块。 | [B2-v1.0](https://github.com/Jiang575800/rsi-expo-ft/releases/tag/B2-v1.0) |

## 按旧记录查找

- [B1](B1_fixed_replay/README.md) 收录 05、06。30 条专家示范、原始 SFT 权重、核准动作窗和固定抽样记录。06 的扩样与 05 的先导分列。
- [B2](B2_online_pipeline/README.md) 收录 08、09、12、14、15。同机起始权重、专家示范、教师菜单与服务、轨迹和运行回执。10、11 仅供构建复用。14 是初评，15 只用于诊断。

10、11 仅作构建依赖。B1 固定图像、动作和采样顺序。B2 保留系统运行记录，15 仅作诊断。改变动作标签的 13 归入 [C1.3](../C_expo_base/C1_vla/C1.3_q_relabel/README.md)。

[返回项目](../../README.md)　[旧编号对照](../versions/README.md)
