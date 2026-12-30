"""本次加载内验证同种子主令的动作、终局和状态逐步一致。"""
import sparse as s


def same_session(model, out, session, stamp):
    stamp("同进程主令重复校验", session=session)
    runs = []
    for j in range(2):
        a = s.rollout(*model, 32, 142, "A")
        s._atomic(out / "checks" / session / f"A{j}.json", a)
        runs.append(a)
    x, y = runs
    same = all(x[k] == y[k] for k in ("blocks","rows","step","success","start","origin"))
    s.require(same, "同进程主令重复不一致")
    old = s._read(out.parent/"trials/full-142/episodes/0012-A.json")
    divergence = next((a["step"] for a,b in zip(x["rows"],old["rows"]) if a!=b), None)
    s._atomic(out / "checks" / session / "check.json", dict(same=same, step=x["step"],
              success=x["success"], first_previous_diff=divergence))
    stamp("同进程主令逐步一致", session=session, step=x["step"], first_previous_diff=divergence)
    restore_views(model, out, stamp)


def restore_views(model, out, stamp):
    """对已经封存的新主令局，仅补存遗漏的双相机图，观测逐步核对。"""
    from contextlib import closing
    from timing_frames import STEPS
    base, _, factory = model
    for item in sorted(out.glob('batches/fresh-*/*/item.json')):
        d = s._read(item)
        path = item.parent / d['session']
        missing = {n for n in STEPS if n<=d["arms"]["A"]["step"] and not (path / f"frames/{n}.png").exists()}
        if not missing:
            continue
        stamp("补齐主令画面", init=d['init'], steps=sorted(missing))
        a = s._read(path/'A.json')
        with closing(factory()) as env:
            obs = env.reset(init_id=a["init"])
            s.require(base.fingerprint(env, obs)==a["start"], "补帧初态错误")
            for row in a["rows"][:max(missing)]:
                obs, _, _, _ = env.step(row["action"])
                s.require(base.fingerprint(env, obs)==row["state"], "补帧前缀错误")
                n = row['step']
                if n in missing:
                    s._atomic(path/f"frames/{n}.png", s._frame(obs))
