"""把已核验的原始观测、推理记录与评测结果封装成可离线查看的回放。"""

import json, base64, zipfile
from verify import verify, read, LOG, HERE, MENU
from contract import check


def render():
    report = verify()
    candidates = read("训练候选.json")
    windows = candidates["windows"]
    used = {k for x in report["updates"] for k in x["ids"]}
    cases = []
    with zipfile.ZipFile(LOG / "records.zip") as records, zipfile.ZipFile(LOG / "episodes.zip") as frames:
        for c in report["collection"]:
            i = c["init"]
            d = json.loads(records.read(f"guided-{i}.json"))
            (audit,) = [a for a in candidates["audits"] if a["init"] == i]
            timeline = []
            for t in sorted(set(range(0, d["step"], 5)) | {d["step"]}):
                row = d["rows"][t - 1] if t else d["origin"]
                raw = frames.read(f"{i}-{t}.jpg")
                check(raw[:2] == b"\xff\xd8" and raw[-2:] == b"\xff\xd9", "图像不完整")
                timeline.append(
                    dict(
                        step=t,
                        closed=row["closed"],
                        placed=row["placed"],
                        put=row.get("prompt") == MENU["PUT"],
                        image=base64.b64encode(raw).decode(),
                    )
                )
            cases.append(
                dict(**c, frames=timeline, audit=audit, used=sum(windows[k]["init"] == i for k in used))
            )
    data = dict(plan=read("plan.json"), report=report, cases=cases, windows=windows)
    html = (HERE / "replay.html").read_text()
    assert html.count("__DATA__") == 1
    raw = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace(
        "<", r"\u003c"
    )
    out = HERE / "任务1全链路回放.html"
    body = html.replace("__DATA__", raw)
    if out.exists():
        check(body == out.read_text(), "已有异版报告")
    else:
        out.write_text(body)
    print(out, len(cases), sum(len(c["frames"]) for c in cases), report["counts"])


if __name__ == "__main__":
    render()
