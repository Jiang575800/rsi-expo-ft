"""增量上传与单次投递。文件已存在且不同则拒绝，永不重置或释放锁。"""
import sys, json, hashlib, zlib, base64
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent))
from cloud import remote

def payload(name):
    if name == 'windows.csv':
        return HERE.parent/'回执/第二轮分阶段65窗候选清单.csv'
    if name not in ('plan.json','versions.json') and not (name.endswith('.py') and name[:-3].isidentifier()):
        raise ValueError(name)
    return HERE/name

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def target(name):
    return 'queue.py' if name=='queue_entry.py' else 'relabel1227/'+name

def upload(name):
    src = payload(name)
    data = base64.b64encode(zlib.compress(src.read_bytes(),9))
    print(remote(f"""
p=work/'relabel1227'
p.mkdir(exist_ok=True)
assert not p.is_symlink() and not work.is_symlink()
data=zlib.decompress(base64.b64decode({data!r}))
f=work/{target(name)!r}
assert hashlib.sha256(data).hexdigest()=={sha(src)!r} and not f.is_symlink()
if not f.exists():
 tmp=f.with_name(f.name+'.'+str(time.time_ns())+'.part')
 with tmp.open('xb') as out:out.write(data)
 os.link(tmp,f)
 tmp.unlink()
assert f.read_bytes()==data, '云端存在异版文件'
print(f.name,len(data),hashlib.sha256(data).hexdigest())
"""),flush=True)

def submit(number,stage,names):
    if not number.isdigit() or len(number)!=3 or int(number)<5 or stage not in ['coverage','scale','finish','repair']:
        raise ValueError('队列编号或步骤无效')
    versions={target(n):sha(payload(n)) for n in ('queue_entry.py',stage+'.py',*names)}
    print(remote(f"""
versions={versions!r}
for k,v in versions.items():
 assert hashlib.sha256((work/k).read_bytes()).hexdigest()==v,k
assert not (work/'RELEASE').exists() and int((work/'supervisor.pid').read_text())==393545
assert any(x.resolve()==root/'gpu2.lock' for x in Path('/proc/393545/fd').iterdir())
f=work/'run-{number}.json'
assert not list(work.glob(f.name+'*'))
args=['queue.py',{stage!r},versions['relabel1227/{stage}.py']]
p=f.with_name(f.stem+'.'+str(time.time_ns())+'.part')
with p.open('x') as out:json.dump(args,out)
os.link(p,f)
p.unlink()
print(f.name, json.loads(f.read_text()))
"""),flush=True)

if __name__=='__main__':
    if sys.argv[1]=='send':
        for name in sys.argv[2:]:upload(name)
    elif sys.argv[1]=='submit':submit(sys.argv[2],sys.argv[3],sys.argv[4:])
