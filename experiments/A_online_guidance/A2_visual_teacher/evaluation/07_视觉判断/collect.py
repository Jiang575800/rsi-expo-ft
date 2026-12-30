"""仅在训练初态核验接口后才发起正式请求。补图全程不调用 VLA。"""
from replay import *
def smoke():
    u.configure()
    import task1_zero_api as base
    case=R/'obs/early-442-11'
    data=st.s._read(case/'path.json')['rows']
    f=D/'train.zip'
    meta=D/'train.json'
    if meta.exists():
        require(sha(f)==st.s._read(meta)['sha'],'训练观测变化')
        return
    tmp=f.with_suffix('.part')
    with closing(u.Factory(st.settings(1)[0],split='train')()) as env,zipfile.ZipFile(tmp,'w') as z:
        env.reset(init_id=11)
        for t,(action,state) in enumerate(data[:5],1):
            obs,_,done,timeout=env.step(action)
            require(base.fingerprint(env,obs)==state and not done and not timeout,'训练复演未通过')
            z.writestr(f'{t}.png',st.s._frame(obs))
    os.replace(tmp,f)
    st.s._atomic(meta,dict(init=11,n=5,sha=sha(f),size=f.stat().st_size))
    print('训练观测已核对',flush=True)
if __name__=='__main__':
    os.umask(0o077)
    cases=check()
    smoke()
    render(cases)
