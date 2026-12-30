# A2 视觉教师自主判断介入时机

**视觉教师先导**　同批 30 局中，无提示 14 局成功，仿真判定 18 局，视觉判定 15 局。

[实验设计、对照和结果](experiments/A_online_guidance/A2_visual_teacher/README.md)　[汇总数据](experiments/A_online_guidance/A2_visual_teacher/results/)　[环境与部署](experiments/README.md)

固定版本 `A2-v1.0`，基于 `v4-base`（`f868e44`）。只收录本实验及必要依赖，其他路线中的文件用于复用。源码包不包含模型、数据或站点凭证。

```sh
python3 -B experiments/snapshot.py
python3 -B experiments/snapshot.py --export ../A2-v1.0-export
```

[查看全部实验](https://github.com/Jiang575800/rsi-expo-ft)　[上游项目说明](docs/EXPO-FT.md)
