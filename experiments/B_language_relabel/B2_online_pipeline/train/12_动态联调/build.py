"""复用原单卡的训练、动态引导和辅助采样。只修改设备、种子、归档与排队接口。"""
from settings import *
import ast,io,zipfile

def change(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)
def build():
    pins=read(W1/'manifest.json')
    for name,h in pins.items():
        p=(W1 if name=='plan.json' else SRC)/name
        assert sha(p.read_bytes())==h,name
    assert pins['plan.json']==PLAN
    read3=(THREE/'run1.py').read_text()
    proof=read3[read3.index('    proof = json.loads'):read3.index('    os.chdir(u.CODE)')]
    proof=change(proof,'D / "reconstruction.json"','D.parent.parent / "rl1229three/reconstruction.json"')
    run=(SRC/'run1.py').read_text()
    run=change(run,'D.parent / "v1"','D.parent.parent / "v1"')
    run=change(run,run[run.index('assert D.name'):run.index('def sha')],f'''spec=json.loads((D/"spec.json").read_bytes())
SEED=spec["seed"]
ON=spec["on"]
BUDGET=64
DEADLINE={END}
assert spec["job"]=="{JOB}" and spec["team"]=="{TEAM}"
assert D==Path({ROOT!r})/("dyn"+str(SEED)+("on" if ON else "off"))
assert os.environ['CUDA_VISIBLE_DEVICES']==os.environ['MUJOCO_EGL_DEVICE_ID']==str(spec["gpu"])
assert os.environ["EXPO_FSDP_DEVICES"]=="1"
''')
    run=change(run,'    u.configure()','    u.configure()\n'+proof)
    run=change(run,'== u.WEIGHTS\n    print("已核验','== proof["actual"]\n    print("已核验')
    run=change(run,'"--seed=621"','f"--seed={SEED}"')
    run=change(run,'gpu=2,','gpu=spec["gpu"], seed=SEED, spec=spec, reconstruction=proof,')
    run=change(run,'if (D / "STOP").exists():','if (D / "STOP").exists() or time.time()>=DEADLINE:')
    run=change(run,'assert not start_step','assert len(buf_placeholder) == 6475\n        assert not start_step'.replace('buf_placeholder','proc.replay_buffer'))
    cycle=(SRC/'cycle.py').read_text()
    cycle=change(cycle,'from run1 import ON,','from run1 import SEED, DEADLINE, spec, ON,')
    cycle=change(cycle,'621 + e','SEED + e')
    cycle=change(cycle,'if (D / "STOP").exists():','if (D / "STOP").exists() or (time.time()>=DEADLINE and train):')
    # 同种子只由 ON 做一次初评，621 ON 使用原 w1 初评。关闭组从原始 SFT 独立初始化。
    cycle=change(cycle,'before = teacher_off(a, task, "before")','before = teacher_off(a, task, "before") if ON and SEED!=621 else []')
    cycle=change(cycle,'and len(before)==120','and len(before)==(120 if ON and SEED!=621 else 0)')
    cycle=change(cycle,'    learner.finish(a, train, state, before, after)','''    learner.finish(a, train, state, before, after)
    # 主终测封存后，只在空档补测独立随机键，保留每局轨迹。与主比较分开。
    extra=[]
    for extra_seed in range(812703,812903):
        for i in TEST:
            for mode in ("expo","vla"):
                if time.time()>=DEADLINE-24 or any((D/n).exists() for n in ("NEXT","STOP")):
                    write(D/"extra-end.json",dict(count=len(extra),at=time.time()))
                    return
                d,_=episode(a,task,i,0,mode,extra_seed,None)
                m=metrics(d)
                assert not m["calls"] and m["version"]==BUDGET and not m["put_steps"] and not m["close_steps"]
                write(D/f"extra-{mode}-{extra_seed}-{i}.json",d)
                extra.append(m)
                with (D/"extra.jsonl").open("a") as fp:
                    print(json.dumps(m,sort_keys=True),file=fp)
                print("独立补测",len(extra),mode,extra_seed,i,m["success"],flush=True)''')
    opt=change((SRC/'optimize.py').read_text(),'jax.random.PRNGKey(621)','jax.random.PRNGKey(protocol["seed"])')
    cycle=change(cycle,"        write(path, d)","        write(path, d)\n        if ON: preserve_success(d,raw,path)")
    cycle+='\n'+(BASE/'success.py').read_text()
    opt=change(opt,'"samples.npz",\n                "egl.json",','"samples.npz", "qsuccess-*.npz",\n                "egl.json",')
    wire=change((SRC/'wire.py').read_text(),'assert D.name=="dyn10task11229"',f'assert D.parent==Path({ROOT!r}) and D.name.startswith("dyn")')
    wire=change(wire,'(D.parent/"relabel1226/RELEASE").exists()',f'(D.parent/"STOP").exists() or time.time()>={END}')
    files={'run1.py':run.encode(),'cycle.py':cycle.encode(),'optimize.py':opt.encode(),'wire.py':wire.encode(),
           'dispatch.py':(SRC/'dispatch.py').read_bytes(),'rules.py':(SRC/'rules.py').read_bytes(),
           'plan.json':(W1/'plan.json').read_bytes(),'lease.py':(BASE/'lease.py').read_bytes()}
    for k,b in files.items():
        if k.endswith('.py'):compile(b,k,'exec')
        save(BASE/'bundle'/k,b,mutable=True)
    files['manifest.json']=pack({k:sha(b) for k,b in files.items()})
    save(BASE/'bundle/manifest.json',files['manifest.json'],mutable=True)
    raw=io.BytesIO()
    with zipfile.ZipFile(raw,'w') as z:
        for k,b in files.items():z.writestr(zipfile.ZipInfo(k),b,compress_type=8)
    return raw.getvalue()
if __name__=='__main__':
    data=build()
    print(len(data),sha(data))
