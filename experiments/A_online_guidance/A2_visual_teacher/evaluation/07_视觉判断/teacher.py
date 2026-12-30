"""逐次观察的真实 Sol 教师。只提交五张顺序观测和固定问题。"""
import base64,hashlib,json,os,re,struct,sys,time,threading
from pathlib import Path
HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'在线引导单卡-20261221'
sys.path.insert(0,str(OLD))
from curl_sol import _send, _HTTPError
from sparse import _atomic, _read, require
PROMPT=('五幅双视角合图对应连续五个控制步，按时间从早到晚排列。每幅左侧是外部相机，右侧是腕部相机。\n'
        '观察画面中的柜子顶层抽屉。仅当这五个时刻都能确认抽屉已经推到底、没有可见开口且保持关闭时回答 CLOSED。任一时刻清楚可见尚未关好，回答 OPEN。遮挡或视角不足以确认时回答 UNCERTAIN。只返回一个标签。')
MODEL='gpt-6.2-sol'
TAGS=['CLOSED','OPEN','UNCERTAIN']
WORK=Path.home()/'.codex/rsi-results/g30v1'
def digest(raw):
    return hashlib.sha256(raw).hexdigest()

def request(frames):
    require(len(frames)==5,'每一个重规划点需要五帧')
    items=[dict(type='input_text',text=PROMPT)]
    for img in frames:
        require(img.startswith(b'\x89PNG\r\n\x1a\n') and struct.unpack('>II',img[16:24])==(512,256)
                and len(img)<1000000,'观测错误')
        items.append(dict(type='input_image',image_url='data:image/png;base64,'+base64.b64encode(img).decode()))
    schema=dict(type='object',properties={'choice':dict(type='string',enum=TAGS)},
                required=['choice'],additionalProperties=False)
    return dict(model=MODEL,reasoning=dict(effort='low'),store=False,service_tier='default',max_output_tokens=512,
                input=[dict(role='user',content=items)],text=dict(format=dict(type='json_schema',
                name='top_drawer',strict=True,schema=schema)))

def parse(body):
    require(re.fullmatch(r'gpt-6\.2-sol(?:-\d{4}-\d\d-\d\d)?',str(body.get('model'))) and
            body.get('service_tier') in (None,'default') and
            (body.get('reasoning') or {}).get('effort','low')=='low','模型或推理档不符')
    if body.get('status')!='completed':return None
    out=[x['text'] for y in body.get('output',[]) if y.get('type')=='message'
          for x in y.get('content',[]) if x.get('type')=='output_text']
    if len(out)==1:
        try:
            v=json.loads(out[0])
            if v in [{'choice':x} for x in TAGS]:return v['choice']
        except (ValueError,TypeError):pass
    return None

def auth():
    if not os.environ.get('RSI_TEACHER_API_KEY', '').strip():
        raise RuntimeError('未设置 RSI_TEACHER_API_KEY')

class Judge:
    def __init__(self,work=WORK):
        self.work=work
        self.stop=threading.Event()
        self.guard=threading.Lock()
        self.consecutive=0

    def ask(self,i,t,frames):
        require((20<=i<50 and t in range(5,250,5)) or (i==11 and t==5),'仅首批 30 局及一个训练初态')
        q=request(frames)
        identity=dict(init=i,t=t,model=MODEL,effort='low',images=list(map(digest,frames)),
                      request_sha=digest(json.dumps(q,sort_keys=True).encode()))
        path=self.work/'answers'/str(i)/f'{t:03}.json'
        if path.exists():
            item=_read(path)
            require(all(item[k]==v for k,v in identity.items()),'输入变化，停止自动复用')
            return item
        require(not self.stop.is_set(),'本轮教师已停')
        rec=dict(**identity,choice=None,time=time.time())
        try:
            body=_send(q)
            rec.update(actual_model=body.get('model'),response_id=body.get('id'),
                       usage=body.get('usage'),choice=parse(body))
            if not rec['choice']:rec['error']='invalid'
        except _HTTPError as e:
            if e.status not in (408,429,500,502,503,504):
                self.stop.set()
                raise RuntimeError(f'真实接口拒绝，HTTP {e.status}') from None
            rec['error']=f'HTTP {e.status}'
        except (TimeoutError,ConnectionError) as exc:
            rec['error']=type(exc).__name__
        rec['seconds']=round(time.time()-rec['time'],3)
        _atomic(path,rec)
        with self.guard:
            self.consecutive=0 if rec['choice'] else self.consecutive+1
            if self.consecutive>=4:
                self.stop.set()
                raise RuntimeError('真实接口连续失败，暂缓其余调用')
        return rec
