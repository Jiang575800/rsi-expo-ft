"""任务1动态教师复测。使用指定团队、作业、混合 SFT 和既有教师配置。"""
from pathlib import Path
import os,sys,time,json,hashlib,re
os.umask(0o077)
BASE=Path(__file__).resolve().parent
LOG=Path(__file__).resolve().parents[2]/'history'
SRC=LOG/'任务1每10步动态引导-20261229'
THREE=LOG/'任务1三卡在线RL-20261229'
OLD=LOG/'任务1三阶段Agent-20261228'
W1=SRC/'回执'
ROOT='/trisol/output/rsi-guide-single-1221/night1229demov2'
JOB='__RSI_JOB_TEACHER__'
TEAM='__RSI_TEAM_TEACHER__'
CMD=['/opt/homebrew/bin/bohr','trisol','train','exec',JOB,'--team',TEAM,'--','python3','-B','-c']
END=1798588800   # 北京时间 12 月 30 日 08:00
SFT='654daa75ecf87cefef88bac3cc14864d66e8771a9357c8dc736cd5cbdfef8775'
PLAN='6e28c4b0847f681a9debaa7a70fc814e8cbbe9b8e37441828823ddf14137a799'
def sha(b):return hashlib.sha256(b).hexdigest()
def read(p):return json.loads(p.read_bytes())
def pack(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def save(p,x,*,mutable=False):
    p.parent.mkdir(parents=True,exist_ok=True)
    b=x if isinstance(x,bytes) else pack(x)
    if p.exists() and not mutable:
        assert p.read_bytes()==b,p
        return
    t=p.with_suffix('.part.'+str(os.getpid()))
    t.write_bytes(b)
    t.replace(p)
def args(name):
    m=re.fullmatch(r'dyn(62[1-9]|63[0-5])(on|off)',name)
    assert m,name
    return int(m[1]),m[2]=='on'
def emit(**event):
    obj=dict(at=time.strftime('%F %T %z'),**event)
    print(pack(obj).decode(),flush=True)
