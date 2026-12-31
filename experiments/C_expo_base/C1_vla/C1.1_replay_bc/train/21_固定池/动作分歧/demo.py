"""训练专家 HDF5 的动作、手、布丁、抽屉与原生入屉谓词。仅用 CPU。"""
import os
os.environ.update(CUDA_VISIBLE_DEVICES="",JAX_PLATFORMS="cpu",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1",NUMBA_NUM_THREADS="1")
import json, hashlib
from pathlib import Path
import numpy as np
import h5py
from libero.libero import benchmark, get_libero_path
from libero.libero.envs.env_wrapper import ControlEnv

out=Path(__file__).resolve().parent
task=json.loads(Path("baseline-180/task.json").read_text())["tasks"][0]
suite=benchmark.get_benchmark_dict()[task["train_suite"]]()
spec=suite.get_task(task["task_id"])
bddl=Path(get_libero_path("bddl_files"))/spec.problem_folder/spec.bddl_file
assert hashlib.sha256(bddl.read_bytes()).hexdigest()==task["bddl_sha256"]
env=ControlEnv(bddl_file_name=str(bddl),use_camera_obs=False,has_offscreen_renderer=False,control_freq=20,horizon=211,ignore_done=True,hard_reset=True)
env.seed(42)
env.env.reset()
goal=next(g for g in env.env.parsed_problem['goal_state'] if g[0].lower()=='in')
sim=env.env.sim
data={}
summary={}
with h5py.File(task["demo_path"],"r") as h:
    assert 'macros_image_convention' in h['data'].attrs
    for j in range(25):
        d=h[f'data/demo_{j}']
        a=np.array(d['actions'][1:],np.float32)
        states=d['states'][1:]
        robot=d['robot_states'][:-1]
        error=float(np.max(np.abs(states[:,1:10]-np.concatenate([d['obs/joint_states'][:-1],d['obs/gripper_states'][:-1]],axis=1))))
        assert np.allclose(robot[:,2:5],d['obs/ee_states'][:-1,:3])
        trace=[]
        inside=[]
        for s,r in zip(states,robot):
            env.set_state(s)
            sim.forward()
            p=sim.data.get_body_xpos("chocolate_pudding_1_main")
            q=sim.data.get_body_xquat("chocolate_pudding_1_main")
            c=sim.data.get_body_xpos("wooden_cabinet_1_cabinet_top")
            trace.append(np.concatenate([r[2:5],p,c,r[:2],r[5:],q[[1,2,3,0]]]))
            inside.append(bool(env.env._eval_predicate(goal)))
        x=np.array(trace)
        near=np.flatnonzero(np.linalg.norm(x[:,:3]-x[:,3:6],axis=1)<=.04)
        up=np.flatnonzero(np.convolve((x[:,5]-x[0,5]>=.02).astype(int),np.ones(5),'valid')==5)
        put=np.flatnonzero(inside)
        print(j,len(a),error,near[:1],up[:1],put[:1],flush=True)
        summary[j]=[int(f[0]) if len(f) else None for f in [near,up,put]]+[len(a),error]
        data[f'a{j}']=a
        data[f'x{j}']=x
env.close()
np.savez(out/'demo.npz',**data)
(out/'demo.json').write_text(json.dumps(summary))
