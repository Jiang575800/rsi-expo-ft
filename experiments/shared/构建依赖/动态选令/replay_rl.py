"""从完整归档生成独立交互回放，不下载外部资源。"""

from verify_rl import verify, load, OUT, HERE
import json, zipfile, base64, io
from PIL import Image


def make(verified=None):
    summary, r, trajectories = verified or verify()
    cases = []
    count = 0
    windows = {}
    for j, (case, a) in enumerate(zip(r["train"], r["episodes"]), 1):
        d = trajectories[j]
        frames = []
        with zipfile.ZipFile(OUT / f"r{j:02d}.zip") as z:
            for t in [*range(0, d["n"], 5), d["n"]]:
                raw = z.read(f"{j}-{t}.jpg")
                with Image.open(io.BytesIO(raw)) as im:
                    assert im.size == (512, 256)
                    im.load()
                row = d["rows"][t - 1] if t else d["origin"]
                frames.append(
                    dict(
                        t=t,
                        closed=row["closed"],
                        placed=row["placed"],
                        image=base64.b64encode(raw).decode(),
                    )
                )
                count += 1
        for w in a["windows"]:
            windows[w["id"]] = w
        fields = dict(case)
        assert fields.pop("blocks") == len(d["blocks"]) == len(frames) - 1
        cases.append(
            dict(
                **fields,
                frames=frames,
                blocks=d["blocks"],
                audit=a,
                decisions=d["decisions"],
            )
        )
    dataset = dict(
        cases=cases,
        windows=windows,
        plan=load(OUT / "plan.json"),
        summary=summary,
        updates=r["updates"],
        before=r["before"],
        after=r["after"],
    )
    data = json.dumps(
        dataset, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).replace("<", r"\u003c")
    src = (HERE / "playback.html").read_text()
    assert src.count("__DATA__") == 1
    html = src.replace("__DATA__", data)
    path = HERE / "动态引导训练回放.html"
    if path.exists():
        assert path.read_text() == html
    else:
        path.write_text(html)
    print(path.name, len(cases), count, len(html))


if __name__ == "__main__":
    make()
