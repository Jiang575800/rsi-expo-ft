"""在 FORCE 证据目录内只读复算。仅依赖 NumPy，输出聚合统计，不加载模型。"""
from pathlib import Path
from collections import Counter
import hashlib
import json
import math
import numpy as np

ROOT = Path('/trisol/output/rsi-task5-force-1218')
STRICT = ROOT/'bank36c'
COVER = ROOT/'cover49'
POINTS = ('接近','近物','搬运','关屉')
POLICIES = ('B','U','V','T','D')
PAIRS = ('UB','VU','DV','TV','DU','DT','TU','DB')
SEED = 202612180
BOOT = 5000

def check(ok,why):
    if not ok:
        raise ValueError(why)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read(path):
    return json.loads(path.read_bytes())

def round6(v):
    return round(float(v),6)

def policy(x,tau):
    """输出按 B、1至4 号候选排序的概率。仅用于原门控已通过的位置。"""
    q = np.array(x['ref_q'],dtype=float)
    check(q.shape==(4,) and np.isfinite(q).all() and 0<tau<math.inf,'候选或温度错误')
    mean = q.mean()
    check(x['gate'] and x['q']<mean and x['top']==q.argmax(),'门控或最高分不符')
    support = q>=mean
    w = np.exp((q-q.max())/tau)*support
    w /= w.sum()
    check(np.allclose(w,x['weights'],atol=1e-9,rtol=1e-7) and
          np.array_equal(support,np.asarray(x['weights'])>0),'候选版本不符')
    eye = np.eye(5)
    return dict(B=eye[0],U=eye[1:].mean(axis=0),V=eye[1:][support].mean(axis=0),
                T=eye[1+x['top']],D=np.r_[0.,x['weights']])

def choice(prob,u):
    check(0<=u<1 and min(prob)>=0 and np.isclose(sum(prob),1),'分位数或概率出错')
    c = np.cumsum(prob,dtype=float)
    return int(np.searchsorted(c/c[-1],u,side='right'))

def delta(x,groups,train_eval=False):
    """布局内保留所有样本，重采样布局。总量单位折回到原来等权状态数。"""
    y = np.array(x,dtype=float)
    ids,inv = np.unique(groups,return_inverse=True)
    check(len(y)==len(groups) and len(ids)>1,'布局数不足')
    rng = np.random.default_rng(SEED)
    n = len(ids)
    samples = rng.multinomial(n,np.full(n,1/n),size=BOOT)[:,inv.reshape(-1)]
    vals = (samples@y)/samples.sum(axis=1)*len(y)
    if train_eval:
        check(n==len(y)==30,'每个初态先跨种子平均一次')
        vals=y[np.random.default_rng(20261218).integers(30,size=(BOOT,30))].sum(axis=1)
    loo = [y[inv!=j].mean()*len(y) for j in range(n)]
    exact = {}
    if train_eval:
        # 用每个初态的两种子平均差值重建有放回抽样的精确离散分布，避免端点的蒙特卡洛波动。
        scores = np.rint(y*2).astype(int)
        check(np.allclose(scores,2*y) and np.max(abs(scores))<=2,'两种子差值超出范围')
        hist = np.bincount(scores+2,minlength=5)
        p = np.ones(1)
        for _ in range(30):
            p = np.convolve(p,hist/30)
        check(np.isclose(p.sum(),1),'离散分布不归一')
        exact = dict(布局净胜分布从负一到正一=hist.tolist(),
                     精确重采样区间=((np.searchsorted(np.cumsum(p),[.025,.975])-60)/2).tolist())
    return dict(**exact,净增=round6(y.sum()),区间=list(map(round6,np.quantile(vals,[.025,.975]))),
                去一布局范围=list(map(round6,[min(loo),max(loo)])),
                正负相同=[int((y>1e-10).sum()),int((y< -1e-10).sum()),int((abs(y)<=1e-10).sum())])

def branch():
    b = STRICT/'branches'
    manifest = read(STRICT/'manifest.json')
    audit = read(b/'audit.json')
    proto = read(b/'protocol.json')
    check(sha(STRICT/'manifest.json')==audit['manifest_sha'] and sha(b/'audit.json')==proto['registration'],'分支登记变动')
    picks = manifest['branch']
    states = {k['row']:k for k in audit['states']}
    check(len(picks)==len(states)==len({x['row'] for x in picks})==24 and
          len({x['init'] for x in picks})==7 and len({x['episode'] for x in picks})==13,'状态数')
    check(Counter(x['phase'] for x in picks)=={j:6 for j in range(4)},'阶段分布')
    wins,rets = [],[]
    shared = {}
    for rep,receipt in enumerate(('204_force37_b1','215_force60_b2'),1):
        folder = b/f'rep{rep}'
        result = read(folder/'result.json')
        check(sha(folder/'result.json')==read(ROOT/f'receipts/{receipt}.json')['output'] and result['passed'],'分支回执变动')
        check(len(result['files'])==rep and len(result['files'][-1])==24,'分支回执数')
        w,g = [],[]
        for x in picks:
            row = x['row']
            path = folder/f'{row}.json'
            check(sha(path)==result['files'][-1][str(row)],'分支文件变动')
            z = read(path)
            check(z['rep']==rep and z['contract']==result['contract'] and z['seed']==SEED+rep*10000000+row and
                  all(z[k]==x[k] for k in ('row','phase','episode','start','init')),'状态不一致')
            a = [z['arms'][k] for k in 'B1234']
            longest = max(a,key=lambda d:len(d['keys']))['keys']
            for j,arm in enumerate(a):
                check(all(arm[k]==a[0][k] for k in ('initial','start','prefix_sha')) and
                      arm['start']['step']==x['start'] and arm['keys']==longest[:len(arm['keys'])] and
                      arm['blocks'][0]['sha']==states[row]['actions'][j],'前缀、噪声或干预动作不配对')
                check(arm['end']<=200 and (arm['success'] or arm['end']==200),'执行步数错误')
                item = (arm['initial'],arm['start'],arm['prefix_sha'],arm['blocks'][0]['sha'])
                check(shared.setdefault((row,j),item)==item,'两套噪声起点不一致')
            weights = policy(x,manifest['tau'])
            matrix = np.array([weights[k] for k in POLICIES])
            w.append(matrix@np.array([v['success'] for v in a],float))
            g.append(matrix@np.array([v['discounted_return'] for v in a],float))
        wins.append(w)
        rets.append(g)
    def totals(arr):
        return {k:round6(v) for k,v in zip(POLICIES,np.sum(arr,axis=0))}
    s = np.mean(wins,axis=0)
    for j,k in enumerate(POLICIES):
        if k!='V':
            check(np.isclose(result['pooled']['all']['arms'][k]['success'],s[:,j].sum()),'与原分支汇总不一致')
    group = [x['init'] for x in picks]
    diff = {}
    for a,d in PAIRS:
        i,j = POLICIES.index(a),POLICIES.index(d)
        y = s[:,i]-s[:,j]
        dr = np.mean(rets,axis=0)[:,i]-np.mean(rets,axis=0)[:,j]
        diff[f'{a}-{d}'] = dict(**delta(y,group),平均折扣回报差=round6(dr.mean()),
                               回报差区间=[round6(v/24) for v in delta(dr,group)['区间']])
    return dict(布局数=len(set(group)),状态数=len(picks),分支数=240,每套=[totals(x) for x in wins],
                合并=totals(s),分阶段={name:totals(s[[x['phase']==i for x in picks]]) for i,name in enumerate(POINTS)},
                合格候选数=sorted(Counter(x['eligible'] for x in picks).items()),比较=diff)

def v_schedule(d_updates,bank,expected=None):
    """从同起点 D 日程构造 V。保留原日程和十步上下文，只替换候选索引与标签。
    d_updates 是原 floss50.schedule(...,'D')[0]。返回相同五元组供既有 apply 接口使用。
    """
    result,identity = [],[]
    for j,(w,slot,label,active,record) in enumerate(d_updates,1):
        check(w.shape==(65,10) and label.shape==(len(slot),10,7) and active.shape==slot.shape,'形状')
        check(np.all((active==0)|(active==1)),'填充行掩码')
        live = np.flatnonzero(active)
        check(len(live)==len(record['选择'])==record['候选行数']==record['门控行数'],'有效行数')
        check(len(set(slot[live]))==len(live) and np.all((slot[live]>=0)&(slot[live]<65)),'重复或越界行')
        original = np.ones_like(w)
        original[slot[live],:5]=0
        check(np.array_equal(w,original),'非 D 监督范围')
        new = label.copy()
        choices = []
        for i,h in zip(live,record['选择'],strict=True):
            entry = bank[h['row']]
            check(h['slot']==slot[i] and entry['gate'] and h['selected']==h['D'],'门控或候选不一致')
            check(entry['normalized'].shape==(4,10,7) and np.isfinite(entry['normalized']).all(),'缺少完整动作')
            check(np.array_equal(entry['normalized'][h['D']].astype(label.dtype),label[i]),'原标签不符')
            q = np.asarray(entry['q'],dtype=float)
            check(q.shape==(5,) and np.isfinite(q).all() and q[0]<q[1:].mean(),'Q 评分不符')
            support = q[1:]>=q[1:].mean()
            check(np.array_equal(support,np.asarray(entry['weights'])>0),'合格集合不符')
            idx = choice(support.astype(float)/support.sum(),h['uniform'])
            new[i] = entry['normalized'][idx]
            choices.append(dict(h,selected=idx,V=idx))
            identity.append([j,int(slot[i]),int(h['row']),idx])
        result.append((w.copy(),slot.copy(),new,active.copy(),dict(record,选择=choices)))
    stamp = hashlib.sha256(json.dumps(identity,separators=(',',':')).encode()).hexdigest()
    check(expected is None or stamp==expected,'V 标签摘要异常')
    return result,stamp

def dry_run(report):
    """用两套原候选张量和真实训练抽样记录做 CPU 接口验收，不进行梯度更新。"""
    meta = read(COVER/'manifest.json')
    data = {x['row']:x for x in meta['blocks'] if x['gate']}
    bank = {}
    for folder in (STRICT,COVER):
        f = folder/'all.npz'
        check(sha(f)==read(folder/'manifest.json')['npz'],'候选动作文件发生变化')
        with np.load(f,allow_pickle=False) as a:
            rows,candidates,scores = (a[k] for k in ('rows','actions','q'))
            for j,row in enumerate(rows):
                if row not in data:
                    continue
                x = data[row]
                check(row not in bank and np.allclose(scores[j],[x['q'],*x['ref_q']],atol=1e-7,rtol=0),'缓存起点不符')
                bank[int(row)] = dict(x,normalized=candidates[j],q=scores[j])
    check(set(data)==set(bank),'未覆盖全部门控起点')
    results = {}
    for seed in (842,942):
        folder = ROOT/f'runs/260_cross67_D_{seed}'
        proof = report['标签复算'][f'{seed}-3卡']
        trace = [json.loads(z)['曝光'] for z in (folder/'更新.jsonl').read_text().splitlines()]
        cap = max(len(t['选择']) for t in trace)
        d_updates = []
        for rec in trace:
            rows = rec['选择']
            w = np.ones((65,10),np.float32)
            labels = np.zeros((cap,10,7),np.float32)
            active = np.zeros(cap,np.float32)
            slot = np.zeros(cap,np.int32)
            for i,h in enumerate(rows):
                slot[i]=h['slot']
                active[i]=1
                w[h['slot'],:5]=0
                labels[i]=bank[h['row']]['normalized'][h['selected']]
            check(w.sum()==rec['原损失权重和'] and active.sum()*5==rec['候选损失权重和'],'权重不符')
            d_updates.append((w,slot,labels,active,rec))
        v,stamp = v_schedule(d_updates,bank,proof['V标签计划摘要'])
        changed = 0
        for old,new in zip(d_updates,v,strict=True):
            w,slot,labels,active,rec = new
            check(all(np.array_equal(old[j],new[j]) for j in (0,1,3)) and w.sum()+active.sum()*5==650,'原监督量变化')
            check(np.all(labels[active==0]==0),'填充受到干预')
            for i,h in enumerate(rec['选择']):
                src = bank[h['row']]['normalized']
                check(np.array_equal(labels[i],src[h['V']].astype(labels.dtype)),'动作上下文被破坏')
                check(np.array_equal(old[2][i],src[h['D']].astype(labels.dtype)),'污染原标签')
                changed += int(not np.array_equal(labels[i,:5],old[2][i,:5]))
        results[seed]=dict(批数=len(v),命中起点数=len(bank),不同前五步窗口=changed,
            不同候选索引=proof['不同选择次数']['D-V'],V标签计划摘要=stamp,每批监督单位=650)
    return results

def exposure(log,manifest,seed):
    bank = {x['row']:x for x in manifest['blocks'] if x['gate']}
    weights = {r:policy(x,manifest['tau']) for r,x in bank.items()}
    hit,support,changed = Counter(),Counter(),Counter()
    gate_trace = []
    overlap = []
    for j,item in enumerate(log,1):
        check(item['更新']==j and np.isfinite(item['损失']),'更新序号或损失')
        batch = item['曝光']
        check(batch['门控行数']==len(batch['选择'])==batch['候选行数'],'门控行数')
        for h in batch['选择']:
            row,slot = h['row'],h['slot']
            check(row in bank and 0<=slot<65 and h['selected']==h['D'],'实际标签错误')
            gate_trace.append((j,slot,row))
            x = bank[row]
            def rng(kind):
                s = f'FORCE-v1/{seed}/{j}/{slot}/{kind}'.encode()
                return np.random.default_rng(int.from_bytes(hashlib.sha256(s).digest()[:16],'little'))
            u = rng('draw').random()
            perm = rng('permute').permutation(4)
            check(h['uniform']==u and h['permutation']==perm.tolist(),'随机分位错误')
            w = weights[row]
            picks = dict(V=choice(w['V'][1:],u),D=choice(w['D'][1:],u),T=x['top'],
                         U=choice(w['D'][1:][perm],u))
            check(all(h[k]==picks[k] for k in 'DUT'),'原抽样复现失败')
            check(w['V'][1+picks['V']]>0,'V 抽到低分候选')
            hit[row]+=1
            support[x['eligible']]+=1
            changed['U低于均值']+=int(w['V'][1+h['U']]==0)
            for a,d in ['DU','DV','DT','TV','VU']:
                changed[a+'-'+d]+=int(picks[a]!=picks[d])
            overlap.append(1-.5*np.abs(w['D']-w['V']).sum())
    check(len(log)==260 and len(set(gate_trace))==len(gate_trace) and
          hit==Counter({r:2*x['exposure'] for r,x in bank.items()}),'门控记录不齐')
    n = len(gate_trace)
    total = len(log)*65*10
    return dict(曝光=n,不同起点=len(hit),合格候选数=sorted(support.items()),改动位置=5*n,
                全部监督=total,改动占百分比=round6(500*n/total),
                不同选择次数=dict(changed),差异占总监督百分比={k:round6(500*v/total) for k,v in changed.items()},
                D与V平均分布重叠=round6(np.mean(overlap)),
                V标签计划摘要=hashlib.sha256(json.dumps([
                    [j,h['slot'],h['row'],choice(weights[h['row']]['V'][1:],h['uniform'])]
                    for j,item in enumerate(log,1) for h in item['曝光']['选择']
                ],separators=(',',':')).encode()).hexdigest())

def evaluate(folder,seed,gpu,arm):
    name = folder.name
    receipt = read(ROOT/'receipts'/(name+'.json'))
    for f in ('完成.json','预检.json','更新.jsonl','评估-130.json','评估-260.json'):
        check(sha(folder/f)==receipt['files'][f],name+f)
    pre,done = read(folder/'预检.json'),read(folder/'完成.json')
    check(pre['代码散列']['manifest.json']==sha(COVER/'manifest.json') and len(pre['设备'])==gpu
          and pre['训练批量']==65 and pre['实际步数']==260 and done['更新']==260 and
          done['训练种子']==seed and done['Q与编辑器及温度更新']==[0]*4,name+' 配置')
    signature = [pre[k] for k in ('初始LoRA散列','初始演员散列','归一化散列','完整260摘要','训练在线动作散列','训练种子')]
    vals = {}
    for u in (130,260):
        a = read(folder/f'评估-{u}.json')
        rows = a['逐局']
        check(a['评估']['sft_only'] and not a['评估']['teacher_calls'] and a['评估']['split']=='test' and
              a['评估种子']==42 and a['训练种子']==seed and a['更新']==u and a['组']==name,name+' 评估配置')
        check([r['初态'] for r in rows]==list(range(20,50)) and all(0<r['步']<=200 for r in rows),'布局或步数异常')
        win = np.array([int(r['整任务成功']) for r in rows])
        entered = np.array([int(r['入屉'] is not None) for r in rows])
        check(sum(win)==a['整任务成功']==receipt['success'][str(u)] and
              30-sum(entered)==a['未入屉'] and sum(entered-win)==a['入屉后未完成'] and
              np.all(win<=entered),'逐局成功数异常')
        vals[u] = np.stack((win,1-entered,entered-win),axis=1)
        signature.append([(r['物理'],r['初始观测'],r['随机键']) for r in rows])
    log = [json.loads(s) for s in (folder/'更新.jsonl').read_text().splitlines()]
    check(len(log)==260,'训练步数')
    if arm in ('D','T','U'):
        check(all(h['selected']==h[arm] for v in log for h in v['曝光']['选择']),'实际抽中候选错误')
    signature.append([(j,h['slot'],h['row'],h['D'],h['U'],h['T']) for j,v in enumerate(log,1) for h in v['曝光']['选择']])
    report = exposure(log,read(COVER/'manifest.json'),seed) if arm=='D' else None
    return vals,signature,report

def train():
    scores,projections,raw = {},{},{}
    for seed,gpus,arms in [(842,3,['B','M','U','T','D','E10']),(942,3,['B','U','D']),(942,2,['B','M','U','T','D','E10'])]:
        group = f'{seed}-{gpus}卡'
        s = {}
        for a in arms:
            folder = ROOT/'runs'/(f'260_cross67_{a}_{seed}'+('_gpu01' if gpus==2 else ''))
            score,common,proj = evaluate(folder,seed,gpus,a)
            if a=='B':
                check_ref = common
            else:
                check(common==check_ref,group+' '+a+' 配对变化 '+str([j for j,(x,y) in enumerate(zip(common,check_ref)) if x!=y]))
            if proj:
                projections[group]=proj
            s[a]=score
        raw[group]=s
        scores[group] = {}
        for u in (130,260):
            score = {a:s[a][u].sum(axis=0).tolist() for a in arms}
            paired,shared = {},{}
            for a,d in [('U','B'),('D','B'),('D','U'),('T','U'),('D','T'),('D','M'),('D','E10'),('T','E10')]:
                if a not in arms or d not in arms:
                    continue
                dif = s[a][u]-s[d][u]
                entered = (s[a][u][:,1]==0)&(s[d][u][:,1]==0)
                shared[a+'-'+d] = [int(sum(entered)),int(sum(dif[entered,0]>0)),int(sum(dif[entered,0]<0))]
                paired[a+'-'+d] = [int(sum(dif[:,0]>0)),int(sum(dif[:,0]<0)),int(sum(dif[:,0]))]
            scores[group][u]=dict(成功_未入屉_入屉未完成=score,独胜_独负_净胜=paired,共同入屉_其中独胜_其中独负=shared)
    check(projections['942-3卡']==projections['942-2卡'],'同种子双卡和三卡标签不一致')
    means = {}
    for u in (130,260):
        means[u] = {}
        for a,d in ('UB','DU','DB'):
            differences = np.mean([raw[k][a][u]-raw[k][d][u] for k in ('842-3卡','942-3卡')],axis=0)
            means[u][a+'-'+d] = dict(**delta(differences[:,0],list(range(20,50)),True),
                                      减少未入屉=round6(-differences[:,1].sum()),减少入屉后未完成=round6(-differences[:,2].sum()))
    return dict(分组=scores,三卡两种子=means,标签复算=projections)

def main():
    paths = [STRICT/'manifest.json',COVER/'manifest.json']
    check([sha(x) for x in paths]==['39d288887fa92e5153c8611edb21d9949c5fd03427d4b509ebcea8bbb05b0efb',
                                   'aff8bfe8d7eb30a33c0dbcad1ef456f2493fd2f3afa34c060cb697828a9e1b8d'],'不是本轮登记的候选版本')
    tau = read(paths[0])['tau']
    check(tau==read(paths[1])['tau'],'温度不一致')
    trained = train()
    return dict(来源=str(ROOT),候选清单摘要=[sha(x) for x in paths],温度=tau,重采样=BOOT,分支随机种子=SEED,训练复算随机种子=20261218,
                闭环分支=branch(),固定池训练=trained,V接口测试=dry_run(trained))

if __name__=='__main__':
    print(json.dumps(main(),ensure_ascii=False,allow_nan=False))
