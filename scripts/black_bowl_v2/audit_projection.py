"""用单独渲染的 MuJoCo 对象分割图核验 50 个原版黑碗初态的最终图像坐标。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed


def run_layout(layout, seed, manifest):
    import mujoco
    from configs.task.libero_pro import get_config
    from expo_ft.env.libero_pro_adapter import LiberoProEnv
    from expo_ft.subtasks import bowl_reference as ref
    from expo_ft.subtasks.left_bowl import TARGET, DISTRACTOR

    entry = json.loads(manifest.read_bytes())["tasks"][0]
    cfg = get_config().to_dict() | entry | dict(train_init_ids=list(range(50)), test_init_ids=[])
    env = LiberoProEnv(SimpleNamespace(**cfg), split="train", seed=seed)
    try:
        obs = env.reset(init_id=layout)
        rgb = obs["image"]
        shape = rgb.shape
        h,w = shape[:2]
        domain = env._sim.env
        sim = domain.sim
        kwargs = dict(width=w, height=h, camera_name="agentview")
        # 这里直接从底层 framebuffer 取图，以送出的真实 obs 验证像素变换。
        framebuffer = sim.render(**kwargs)
        rgb_render = framebuffer[::-1,::-1]
        token = sim.render(**kwargs,segmentation=True)[::-1,::-1]
        differences = int(np.count_nonzero(rgb_render != rgb))
        other_orientations = {name:int(np.count_nonzero(image!=rgb)) for name,image in
                              (("原始",framebuffer), ("只反转纵轴",framebuffer[::-1]), ("只反转横轴",framebuffer[:,::-1]))}
        objtype, objid = token[...,0],token[...,1]
        rows = {}
        for body in (TARGET, DISTRACTOR):
            center = ref.project_target(env, shape) if body == TARGET else ref._project_body(env, shape, body)
            root_id = domain.obj_body_id[body]
            descendants = {root_id}
            for i,parent in enumerate(sim.model.body_parentid):
                if parent in descendants:
                    descendants.add(i)
            geoms = np.flatnonzero(np.isin(sim.model.geom_bodyid, list(descendants)))
            mask = (objtype == int(mujoco.mjtObj.mjOBJ_GEOM)) & np.isin(objid, geoms)
            yy,xx=np.where(mask)
            if not len(xx):
                raise ValueError(f"{layout} 视图缺少可见目标 {body}")
            x,y=center
            bbox = [int(xx.min()),int(yy.min()),int(xx.max()),int(yy.max())]
            centroid = np.array([xx.mean(), yy.mean()])
            rows[body] = dict(projected_xy=center, visible_pixels=len(xx), bbox_xyxy=bbox,
                              visible_centroid_xy=centroid.tolist(), in_own_mask=bool(mask[y,x]),
                              mask_rgb_diff_channels=int(np.count_nonzero(rgb_render[mask]!=rgb[mask])),
                              center_rgb_diff_channels=int(np.count_nonzero(rgb_render[y,x]!=rgb[y,x])),
                              distance_to_visible_centroid_px=float(np.linalg.norm(centroid - center)),
                              distance_to_nearest_mask_px=float(np.sqrt(((xx-x)**2 + (yy-y)**2).min())))
        return dict(layout=layout, seed=seed, shape=list(shape), rgb_diff_channels=differences,
                    other_orientations_diff_channels=other_orientations,
                    rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(), objects=rows)
    finally:
        env.close()


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("manifest",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--workers",type=int,default=4)
    args=cli.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or os.environ.get("MUJOCO_GL")!="osmesa":
        raise ValueError("只允许 CPU/OSMesa")
    args.output.mkdir(parents=True,exist_ok=True)
    first={9:44,12:45,5:51,0:69}
    inputs=list(first) + [i for i in range(50) if i not in first]
    with ProcessPoolExecutor(args.workers) as pool:
        jobs=[pool.submit(run_layout, layout,first.get(layout,42),args.manifest) for layout in inputs]
        for job in as_completed(jobs):
            row=job.result()
            (args.output / f"{row['layout']:02}.json").write_text(json.dumps(row))
            print(row["layout"],[r["projected_xy"] for r in row["objects"].values()],
                  [r["in_own_mask"] for r in row["objects"].values()],row["rgb_diff_channels"],flush=True)


if __name__=="__main__":
    main()
