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
