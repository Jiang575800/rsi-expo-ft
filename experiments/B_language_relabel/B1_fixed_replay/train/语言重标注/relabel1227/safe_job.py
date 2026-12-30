"""原 worker 和采集进程的写盘保护。中断的两份权重从 LoRA 续评。"""
from protocol import *
import errno,runpy,shutil,copy

INTERRUPTED={
    'coverage-relabel-621':('tmp-coverage-relabel-621-1798347250870690555',56,
        '586f6e671bd33ce8fb30d376bb4ea550fc0afd7499f34b0734ecadb148db8b95'),
    'coverage-relabel-623':('tmp-coverage-relabel-623-1798348202963670269',2,
        '16e67df38a0f701ccc97b03c4e6557565d2efd901453713b349e59f1ffbedec4')}

def resilient(func):
    def call(path,*a,**kw):
        while True:
            try:return func(path,*a,**kw)
            except OSError as exc:
                if exc.errno not in (errno.ENOSPC,errno.EDQUOT):raise
                print('共享存储暂满，保留当前进度并等候',path,flush=True)
                time.sleep(45)
    return call

original_write=pilot.write_json
@resilient
def write(path,value):
    tmp=path.with_name(path.name+'.'+str(time.time_ns())+'.safe')
    original_write(tmp,value)
    os.link(tmp,path)
    tmp.unlink()

@resilient
def save_npz(path,*a,**kw):
    tmp=path.with_name(path.name+'.'+str(time.time_ns())+'.safe')
    with tmp.open('xb') as handle:original_save(handle,*a,**kw)
    os.link(tmp,path)
    tmp.unlink()

def restore(folder,factory,base,name):
    import jax
    import rsi_single as u
    from flax.traverse_util import unflatten_dict
    old,count,lora=INTERRUPTED[name]
    seed=int(name[-3:])
    src=HOME/old
    cfg=read(src/'config.json')
    vr.verify_config(cfg,'relabel',seed,read(HOME/'staged/verified.json')['sha256'])
    require(cfg['demos']==read(OLD/f'relabel-{seed}/config.json')['demos'],'专家顺序变化')
    vr.verify_losses(src/'loss.jsonl',.25)
    require(vr.verify_lora(src/'lora.npz')==lora,'保存的 LoRA 已变化')
    task=factory.config
    order=[(s,i) for s in pilot.EVAL for i in task.test_init_ids]
    paths=[src/f'{s}-{i}.json' for s,i in order]
    for j,(s,i) in enumerate(order[:count]):vr.verify_episode(read(paths[j]),i,s)
    require(not any(x.exists() and x.stat().st_size for x in paths[count:]),'中断位置变化')
    folder.mkdir()
    for filename in ('config.json','loss.jsonl','lora.npz'):
        os.link(src/filename,folder/filename)
    print('权重、训练记录和有效前缀已核对',name,count,flush=True)
    actor,state=pilot.init_model(u,task)
    initial=pilot.trainable(state,actor)
    with np.load(src/'lora.npz',allow_pickle=False) as saved:
        require(set(saved.files)==set(initial),'可训练张量名称变化')
        update={k:jax.device_put(saved[k],x.sharding) for k,x in initial.items()}
        state.params.replace_by_pure_dict(unflatten_dict(update,sep='/'))
        restored=pilot.trainable(state,actor)
        require(all(np.array_equal(np.asarray(restored[k]),saved[k]) for k in saved.files),'恢复后 LoRA 不同')
    def evaluate(keys,dst):
        sub=copy.copy(task)
        for s in cfg['eval_seeds']:
            ids=[i for t,i in keys if t==s]
            if not ids:continue
            pilot.EVAL=(s,)
            sub.test_init_ids=ids
            pilot.evaluate(u,base,actor,state,sub,dst)
    audit_path=folder/'复核'
    audit_path.mkdir()
    evaluate(order[:1],audit_path)
    same=read(audit_path/paths[0].name)==read(paths[0])
    print('首局逐字段一致',same,flush=True)
    if same:
        for x in paths[:count]:os.link(x,folder/x.name)
        begin=count
    else:
        # 浮点或环境差异时整组用同一份恢复后的权重重新测，避免合并不一致的前缀。
        os.link(audit_path/paths[0].name,folder/paths[0].name)
        begin=1
    write(folder/'restored.json',dict(原目录=old,保存权重=lora,首局逐字段一致=same,继承有效评测=count if same else 0))
    print('开始续评',name,'本次剩余',len(order)-begin,flush=True)
    evaluate(order[begin:],folder)
    write(folder/'complete.json',dict(episodes=150,updates=65))

if __name__=='__main__':
    original_save=np.savez
    np.savez=save_npz
    pilot.write_json=write
    script=sys.argv[1]
    if script in INTERRUPTED:
        originals()
        out=Path(sys.argv[-1])
        pilot.make_cache=lambda path,factory,base:restore(path,factory,base,script)
        sys.argv=['pilot.py','cache','--cache',str(out)]
        pilot.main()
    else:
        require(script in ('worker.py','harvest.py'),'未授权步骤')
        sys.argv=sys.argv[1:]
        runpy.run_path(str(HOME/script),run_name='__main__')
