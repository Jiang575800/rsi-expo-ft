"""只读打开 Orbax 存档中的标量，不加载网络或创建训练任务。"""
import json
import math
from pathlib import Path
import tensorstore as ts

result = []
for arm in ("baseline-180", "baseline-frozen-vla-180"):
    root = Path(arm) / "runs" / "baseline"
    for p in sorted(root.glob("host-*.json"), key=lambda x: int(x.stem.split("-")[1])):
        row = json.loads(p.read_text())
        ckpt = (root / "checkpoints" / str(row["step"]) / "params").resolve()
        kv = {"driver": "ocdbt", "base": ckpt.as_uri() + "/"}
        arr = ts.open({"driver": "zarr", "kvstore": kv, "path": "temp_params.log_temp"},
                      open=True, read=True).result()
        val = float(arr.read().result())
        result.append(dict(分组=arm,环境步=row["step"],更新=row["updates"],温度对数=val,温度=math.exp(val)))
print(json.dumps(result,ensure_ascii=False,indent=2))
