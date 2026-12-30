# B1 固定动作下的语言重标注

**重标注模块独立验证**　相同动作只换语言标签，52 条组从 52.13% 升至 58.13%，15 组配对均提高。

[实验设计、对照和结果](experiments/B_language_relabel/B1_fixed_replay/README.md)　[汇总数据](experiments/B_language_relabel/B1_fixed_replay/results/)　[环境与部署](experiments/README.md)

固定版本 `B1-v1.0`，基于 `v4-base`（`f868e44`）。只收录本实验及必要依赖，其他路线中的文件用于复用。源码包不包含模型、数据或站点凭证。

```sh
python3 -B experiments/snapshot.py
python3 -B experiments/snapshot.py --export ../B1-v1.0-export
```

[查看全部实验](https://github.com/Jiang575800/rsi-expo-ft)　[上游项目说明](docs/EXPO-FT.md)
