"""两目标使用相同初态、图像和回放物理状态，检验短任务和长任务成功信号。"""
import json,os,h5py,hashlib
from pathlib import Path
from types import SimpleNamespace
from expo_ft.env.libero_pro_adapter import LiberoProEnv
from configs.task.libero_pro import get_config

d=Path(os.environ['R'])/'data'
r=json.loads((d/'receipt.json').read_text())
results={}
for goal in ("5S","5L"):
    os.environ["RSI_GOAL"]=goal
    cfg=get_config().to_dict()
    cfg.update(json.loads((d/(goal+'.json')).read_text())["tasks"][0])
    assert cfg["train_init_ids"]==list(range(14)) and cfg["test_init_ids"]==list(range(20,50))
    env=LiberoProEnv(SimpleNamespace(**cfg),split="train",seed=7042)
    try:
        o=env.reset(init_id=0)
        assert o['prompt']==r['menu'][goal] and env.max_episode_steps==200
        init={k:hashlib.sha256(o[k].tobytes()).hexdigest() for k in ('state','image','wrist_image')}
        assert env.step([0.]*6+[-1.])[1:]==(0.,False,False)
        hits=[]
        with h5py.File(r['source'],'r') as h:
            for record in r['records']:
                s=h['data/demo_%d/states'%record['demo_id']]
                for target in ('5S','5L'):
                    env._sim.set_state(s[record['first_state_index'][target]])
                    env._sim.env.sim.forward()
                    hits.append(env._goal_success(env._sim.check_success()))
                    assert hits[-1]==(goal=='5S' or target=='5L')
        results[goal]=dict(init=init,hits=sum(hits),total=len(hits),prompt=o['prompt'])
    finally:
        env.close()
assert results['5S']['init']==results['5L']['init']
print(results)
(d.parent/"smoke.json").write_text(json.dumps(results,indent=2))
