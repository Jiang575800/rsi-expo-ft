# A1 在线引导的介入时机与跨任务检验

**仿真状态对照**　任务 1 关稳后提醒放碗，345/690 → 402/690。任务 5 立即切令下降 3.08 个百分点。

[实验设计、对照和结果](experiments/A_online_guidance/A1_guidance_effect/README.md)　[汇总数据](experiments/A_online_guidance/A1_guidance_effect/results/)　[环境与部署](experiments/README.md)

固定版本 `A1-v1.0`，基于 `v4-base`（`f868e44`）。只收录本实验及必要依赖，其他路线中的文件用于复用。源码包不包含模型、数据或站点凭证。

```sh
python3 -B experiments/snapshot.py
python3 -B experiments/snapshot.py --export ../A1-v1.0-export
```

[查看全部实验](https://github.com/Jiang575800/rsi-expo-ft)　[上游项目说明](docs/EXPO-FT.md)
