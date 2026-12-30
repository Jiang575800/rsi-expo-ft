"""EXPO 联合更新，逐次登记真实回放、动作窗口和模型参数。"""

import json, sys, time, hashlib, zipfile, os
from pathlib import Path
import numpy as np
import jax
from flax.traverse_util import flatten_dict
from expo_ft.libero_driver import encode_aux_batch
from run1 import ON, D, write, sha, u
from cycle import MENU, read
from rules import audit, choose, tag


def steps(a):
    return dict(
        critic=int(a.critic.step),
        editor=int(a.edit_actor.step),
        actor=int(a.actor_train_state.step),
        temp=int(a.temp.step),
        filter=int(a.filter_critic.step),
    )


def tensors(a, cached=False):
    cache = a._infer_cache if cached else {}
    state = cache.get("actor_train_state", a.actor_train_state)
    vla = flatten_dict(
        state.params.filter(a.actor.train_config.trainable_filter).to_pure_dict(),
        sep="/",
    )
    assert len(vla) == 20 and all("lora" in name for name in vla)
    groups = dict(
        vla=vla,
        critic=a.critic.params,
        editor=cache.get("edit_actor_params", a.edit_actor.params),
        encoder=cache.get("batch_encoder_params", a.batch_encoder.params),
        target=cache.get("target_critic_params", a.target_critic.params),
        temperature=a.temp.params,
        noise_q=a.filter_critic.params,
    )
    return {
        name: {
            jax.tree_util.keystr(k): x
            for k, x in jax.tree_util.tree_leaves_with_path(tree)
        }
        for name, tree in groups.items()
    }


def hp(v):
    x = np.asarray(jax.device_get(v))
    assert np.isfinite(x).all()
    return hashlib.sha256(x.tobytes()).hexdigest()


def fingerprints(a):
    h = {k: {n: hp(v) for n, v in g.items()} for k, g in tensors(a).items()}
    # 直接检查执行时使用的推理缓存，发现过期参数就中止。
    assert a._infer_cache is not None
    for k, g in tensors(a, True).items():
        if k in ("vla", "target", "encoder", "editor"):
            assert {n: hp(v) for n, v in g.items()} == h[k], k
    assert all(h.values())
    return h


def changes(x, y):
    return {
        group: sum(v != y[group][k] for k, v in g.items()) for group, g in x.items()
    }


def instrument(buf):
    original = buf._audit_v4_draw

    def track(indices, batch, success_only):
        original(indices, batch, success_only)
        ids = np.asarray(indices).reshape(-1)
        if success_only:
            assert (ids < buf._v4_demo_count).all() and len(ids) == 6
            buf.main_ids = ids.tolist()
        else:
            valid = np.asarray(batch["valids"]).reshape(-1) > 0
            assert len(ids) == len(valid) == 120
            buf.q_ids = ids.tolist()
            buf.q_valid = valid.tolist()

    buf._audit_v4_draw = track


class Learner:
    def __init__(self, a, p, protocol):
        self.p = p
        self.buf = p.replay_buffer
        instrument(self.buf)
        self.protocol = protocol
        self.windows = {}
        self.samples = {}
        self.episodes = []
        self.used = []
        self.log = []
        self.combine = jax.random.PRNGKey(protocol["seed"])
        self.marks = [dict(ep=10, counters=steps(a), params=fingerprints(a))]
        assert not any(steps(a).values())
        self.cursor = protocol["expert_end"]
        print("初始参数核验完成", steps(a), self.cursor, flush=True)

    def add(self, d, obs, response):
        e = d["e"]
        if ON:
            assert response["input"] == sha(D / f"r{e:02d}.zip")
            result = audit(d, response["review"], sha(D / f"train-{e:02d}.json"))
        else:
            assert response is None and not obs
            result = dict(e=e,i=d["i"],success=d["success"],events=[],windows=[])
        result["policy_step"]=d["version"]
        assert e == len(self.episodes) + 1
        # 检查在线池从未把失败轨迹或关屉动作改写为整局成功。
        begin = self.cursor
        self.cursor += d["n"]
        segment = slice(begin, self.cursor)
        data = self.buf.dataset_dict
        assert np.all(data["is_success"][segment] == d["success"])
        assert np.array_equal(
            np.array(data["rewards"][segment]).reshape(-1),
            [v["reward"] for v in d["rows"]],
        )
        assert np.array_equal(
            np.array(data["dones"][segment]).reshape(-1),
            [v["terminal"] for v in d["rows"]],
        )
        result.update(begin=begin, end=self.cursor)
        self.episodes.append(result)
        for w in result["windows"]:
            idx = w["id"]
            assert idx not in self.samples
            block = d["rows"][w["start"] : w["last"]]
            assert tag(block) == w["actions"] and len(block) == 10
            item = dict(
                **obs[w["start"]],
                actions=np.array([x["action"] for x in block], np.float32),
            )
            assert (
                item["image"].shape == item["wrist_image"].shape == (256, 256, 3)
                and item["state"].shape == (8,)
                and item["actions"].shape == (10, 7)
            )
            self.windows[idx] = w
            self.samples[idx] = item
        print(
            "局末核验",
            e,
            d["success"],
            [(x["label"], x["reason"]) for x in result["events"]],
            flush=True,
        )
        write(D / f"audit-{e:02d}.json", result)

    def fit(self, a, count, e):
        assert self.cursor == len(self.buf) and len(self.episodes) == e

        def encode(ids, control):
            items = []
            for idx in ids:
                w = self.windows[idx]
                item = {k: v.copy() for k, v in self.samples[idx].items()}
                items.append(
                    {**item, "prompt": MENU["MAIN" if control else w["label"]]}
                )
            return encode_aux_batch(
                items, a.actor.input_transforms, a.actor.input_model_transforms, 7
            )

        a = a.replace(
            _infer_cache=None, rng=jax.device_put(a.rng, a.actor.replicated_sharding)
        )
        for i in range(count):
            t0 = time.time()
            assert not (D / "STOP").exists()
            batch, main, self.combine = self.p.next_batch(self.combine)
            assert len(main["actions"]) == 6 and len(batch["actions"]) == 120
            ids = choose(self.windows, self.used) if ON else []
            sub = None
            if ids:
                sub = encode(ids, False)
                control = encode(ids, True)
                assert all(
                    not np.array_equal(x, y)
                    for x, y in zip(
                        sub["tokenized_prompt"], control["tokenized_prompt"]
                    )
                )
                for k in ("state", "image", "full_actions"):
                    assert all(
                        np.array_equal(x, y)
                        for x, y in zip(
                            jax.tree.leaves(sub[k]), jax.tree.leaves(control[k])
                        )
                    )
            qids = self.buf.q_ids
            valid = self.buf.q_valid
            assert len(qids) == 120 and len(self.buf.main_ids) == 6
            n = len(self.log) + 1
            print("开始更新", e, n, ids, flush=True)
            start = steps(a)
            a, m = a.update(
                a,
                batch,
                20,
                main,
                sub_actor_batch=sub,
                lambda_sub=0.25 if ids else 0.0,
                refresh_infer_cache=False,
            )
            vals = {
                k: float(v)
                for k, v in jax.device_get(m).items()
                if np.ndim(v) == 0
                and (
                    "loss" in k
                    or k
                    in (
                        "actor_lr",
                        "actor_grad_norm",
                        "critic_grad_norm",
                        "filter_skipped_updates",
                        "td_denoised_trajectories",
                    )
                )
            }
            assert all(np.isfinite(list(vals.values())))
            if ids:
                assert vals["actor_sub_loss"] > 0 and np.isclose(
                    vals["actor_loss"],
                    vals["actor_main_loss"] + 0.25 * vals["actor_sub_loss"],
                    rtol=1e-4,
                    atol=1e-6,
                )
            if not ids:
                assert sub is None and np.isclose(vals.get("actor_sub_loss",0.),0.)
                assert np.isclose(vals["actor_loss"],vals.get("actor_main_loss",vals["actor_loss"]))
            end = steps(a)
            assert {k: end[k] - start[k] for k in start} == dict(
                actor=1,
                editor=1,
                temp=1,
                critic=20,
                filter=20 - int(vals["filter_skipped_updates"]),
            )
            self.used.extend(ids)
            rec = dict(
                ep=e,
                u=n,
                ids=ids,aux_weight=.25 if ids else 0.,prompts=[self.windows[k]["label"] for k in ids],
                main=self.buf.main_ids,
                qids=qids,
                valid=valid,
                draw=dict(self.buf.v4_draw_counts),
                metrics=vals,
                counts=end,
                elapsed=time.time() - t0,
            )
            write(D / f"update-{n:03d}.json", rec)
            self.log.append(rec)
            print(
                "已更新",
                n,
                end,
                ids,
                vals["actor_loss"],
                vals["edit_actor_loss"],
                vals["mean_critic_loss"],
                rec["elapsed"],
                flush=True,
            )
        a = a.cache_infer_params()
        mark = dict(ep=e, counters=steps(a), params=fingerprints(a))
        mark["changed"] = changes(self.marks[-1]["params"], mark["params"])
        assert all(
            mark["changed"][k] > 0 for k in ("critic", "editor", "vla", "target")
        )
        self.marks.append(mark)
        print("推理权重已刷新", mark["changed"], flush=True)
        return a

    def sufficient(self):
        used = [self.windows[k] for k in self.used]
        return (
            bool(used)
            and any(not x["success"] for x in used)
            and any(x["label"] == "CLOSE" for x in used)
            and any(x["label"] == "PUT" for x in used)
        )

    def export(self, a):
        ids = list(self.windows)
        obj = {
            k: np.stack([self.samples[i][k] for i in ids]) for k in (self.samples[ids[0]] if ids else [])
        }
        np.savez_compressed(D / "samples.npz", **obj, ids=np.asarray(ids))
        with np.load(D / "samples.npz", allow_pickle=False) as z:
            assert all(np.array_equal(z[k], v) for k, v in obj.items())
        params = {
            g + "/" + name: np.asarray(x)
            for g, tree in tensors(a).items()
            for name, x in tree.items()
        }
        np.savez(D / "weights.npz", **params)
        with np.load(D / "weights.npz", allow_pickle=False) as z:
            for k, v in params.items():
                assert z[k].tobytes() == v.tobytes()
        self.weights = sha(D / "weights.npz")
        self.protocol.update(
            files={
                p.name: sha(p)
                for p in [
                    D / (self.protocol["run"] + ".py"),
                    D / "cycle.py",
                    D / "dispatch.py",
                    D / "optimize.py",
                    D / "rules.py",
                    D / "lease.py",
                ]
            },
            weights=self.weights,
            samples=sha(D / "samples.npz"),
            cases=[x["i"] for x in self.episodes],
        )
        write(D / "weights.json", dict(protocol=self.protocol, marks=self.marks))
        print("已封存权重，开始双路终测", self.weights, flush=True)

    def finish(self, a, train, state, before, after):
        assert self.marks[-1]["params"] == fingerprints(a)
        result = dict(
            protocol=self.protocol,
            marks=self.marks,
            train=train,
            state=state,
            before=before,
            after=after,
            episodes=self.episodes,
            used=self.used,
            updates=self.log,
        )
        write(D / "result.json", result)
        tmp = D / "verified.part"
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as z:
            for name in [
                "result.json",
                "samples.npz", "qsuccess-*.npz",
                "egl.json",
                "plan.json",
                "before-*.json",
                "after-*.json",
                "train-*.json","audit-*.json","update-*.json","trained.json",
                "answer-*.json",
            ]:
                for p in sorted(D.glob(name)):
                    z.write(p, p.name)
        tmp.replace(D / "verified.zip")
        done = dict(
            archive=sha(D / "verified.zip"),
            state=state,
            weights=self.weights,
            finished=time.time(),
        )
        write(D / "done.json", done)
        print("完成", done, flush=True)
