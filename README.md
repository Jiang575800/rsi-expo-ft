# C5 冻结 VLA 的在线训练与 300 局续训

**在线训练稳定性**　第 60 局为 9/30，第 300 局主评 27/30。同一权重更换评估种子后为 22/30。

[实验设计、对照和结果](experiments/C_expo_base/C5_online_rl/README.md)　[汇总数据](experiments/C_expo_base/C5_online_rl/results/)　[环境与部署](experiments/README.md)

固定版本 `C5-v1.0`，基于 `v4-base`（`f868e44`）。只收录本实验及必要依赖，其他路线中的文件用于复用。源码包不包含模型、数据或站点凭证。

```sh
python3 -B experiments/snapshot.py
python3 -B experiments/snapshot.py --export ../C5-v1.0-export
```

[查看全部实验](https://github.com/Jiang575800/rsi-expo-ft)　[上游项目说明](docs/EXPO-FT.md)
