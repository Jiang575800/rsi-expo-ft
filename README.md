# B2 在线引导与事后监督的全链路联调

**仅系统联调**　选令、回放、联合更新和撤教师评测均已跑通。不能用这组结果验证或否定重标注模块。

[实验设计、对照和结果](experiments/B_language_relabel/B2_online_pipeline/README.md)　[汇总数据](experiments/B_language_relabel/B2_online_pipeline/results/)　[环境与部署](experiments/README.md)

固定版本 `B2-v1.0`，基于 `v4-base`（`f868e44`）。只收录本实验及必要依赖，其他路线中的文件用于复用。源码包不包含模型、数据或站点凭证。

```sh
python3 -B experiments/snapshot.py
python3 -B experiments/snapshot.py --export ../B2-v1.0-export
```

[查看全部实验](https://github.com/Jiang575800/rsi-expo-ft)　[上游项目说明](docs/EXPO-FT.md)
