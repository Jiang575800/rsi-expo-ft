"""在原工作区独立目录布置新试验。使用共同的 GPU 2 文件锁，不干涉其他卡和作业。"""
import ast, base64, hashlib, pathlib, sys, zlib, json, shlex
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'在线引导单卡-20261221'))
from deploy_local import run, root
target = root+'/relabel1226'
def remote(body):
    return run('from pathlib import Path\nimport os,sys,time,subprocess,json,hashlib,zlib,base64,fcntl\n'
               f'root=Path({root!r}); work=Path({target!r}); os.umask(0o077)\n'+body)
def send(name, previous=None):
    b=(HERE/name).read_bytes()
    assert name in ('pilot.py','audit.py','compare.py','runner.py','test_pilot.py','preflight.py','verify_results.py','test_verify_results.py','conclusion.py')
    print(remote(f"""
work.mkdir(mode=0o700,exist_ok=True)
assert not work.is_symlink()
f=work/{name!r}
data=zlib.decompress(base64.b64decode({base64.b64encode(zlib.compress(b,9))!r}))
assert hashlib.sha256(data).hexdigest()=={hashlib.sha256(b).hexdigest()!r}
if f.exists():
 old=hashlib.sha256(f.read_bytes()).hexdigest()
 if f.read_bytes()!=data:
  assert old=={previous!r} and f.is_file() and not f.is_symlink()
  bak=f.with_name(f.name+'.'+old+'.bak')
  if not bak.exists():bak.write_bytes(f.read_bytes())
  assert hashlib.sha256(bak.read_bytes()).hexdigest()==old
  part=f.with_suffix('.new')
  with part.open('xb') as out:out.write(data)
  part.replace(f)
else:
 with f.open('xb') as out:out.write(data)
print(f.name, len(data))"""),flush=True)
def install():
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(send,('audit.py','pilot.py','compare.py','test_pilot.py')))
    src=ast.parse((HERE/'fetch.py').read_text())
    query=next(ast.literal_eval(s.value) for s in src.body if isinstance(s,ast.Assign) and s.targets[0].id=='QUERY')
    print(remote("""
import gzip
sys.path.insert(0,str(work))
import audit
for seed in audit.DIGEST:
 items=[]
 for arm in 'AC':
  low, high=0,12
  exec("""+repr(query.split("raw = json.dumps(data")[0])+""")
  items.extend(data)
 raw=json.dumps(items,sort_keys=True,separators=(',',':')).encode()
 assert hashlib.sha256(raw).hexdigest()==audit.DIGEST[seed]
 f=work/f'early-{seed}.json.gz'
 if not f.exists():
  with f.open('xb') as h:h.write(gzip.compress(raw,mtime=0))
print(audit.audit(audit.load())[0])
"""),flush=True)
def reserve():
    print(remote("""
work.mkdir(mode=0o700,exist_ok=True)
assert not work.is_symlink()
lock=(root/'gpu2.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def gpu(flag,field):
 return subprocess.check_output(['nvidia-smi','--id=2',f'--query-{flag}={field}','--format=csv,noheader'],text=True).strip()
assert gpu('gpu','uuid')=='__RSI_GPU_2__' and not gpu('compute-apps','pid')
base='/trisol/output/rsi-task2-sol-1209/runtime'
env=dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES='2',MUJOCO_EGL_DEVICE_ID='2', EXPO_FSDP_DEVICES='1', PYOPENGL_PLATFORM='egl',MUJOCO_GL='egl',JAX_PLATFORMS='cuda', XLA_PYTHON_CLIENT_PREALLOCATE='false', JAX_ENABLE_COMPILATION_CACHE='false', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2', PYTHONDONTWRITEBYTECODE='1', GUIDE_OUTPUT=str(work), GUIDE_ROOT=str(root),RSI_RENDER_REPORT=str(work/'render.json'), PATH=base+'/env/bin:'+os.environ['PATH'],LD_LIBRARY_PATH=base+'/egl/lib:'+os.environ.get('LD_LIBRARY_PATH',''),__EGL_VENDOR_LIBRARY_FILENAMES=base+'/nvidia-user/10_nvidia.json')
script='''from pathlib import Path
import time,subprocess,sys,os
from datetime import datetime as dt
print('reserved',os.getpid(),dt.now(),flush=True)
while not Path('RELEASE').exists():
 for f in sorted(Path('.').glob('run-*.json')):
  if Path(f.name+'.started').exists():continue
  import json
  args=json.loads(f.read_bytes())
  assert args[0] in ('pilot.py','queue.py','preflight.py')
  Path(f.name+'.started').write_text(str(time.time()))
  with Path(f.name+'.log').open('xb') as log:
   p=subprocess.Popen([sys.executable,'-B','-u']+args,stdout=log,stderr=subprocess.STDOUT)
   Path(f.name+'.pid').write_text(str(p.pid))
   ret=p.wait()
  Path(f.name+'.exit').write_text(str(ret))
  print(f.name,ret,dt.now(),flush=True)
 time.sleep(4)
'''
with (work/'supervisor.log').open('ab') as log:
 p=subprocess.Popen([base+'/env/bin/python','-u','-B','-c',script],cwd=work,env=env,pass_fds=(lock.fileno(),),stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
(work/'supervisor.pid').write_text(str(p.pid))
print('reservation',p.pid)
"""),flush=True)
def submit(name,args):
    print(remote(f"""
f=work/('run-'+{name!r}+'.json')
assert not f.exists()
temp=f.with_suffix('.part')
temp.write_text(json.dumps({args!r}))
temp.rename(f)
print(f.name)
"""),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='start':
        reserve()
        install()
        submit('001',['pilot.py','cache','--cache','cache'])
    elif sys.argv[1]=='install':
        install()
    elif sys.argv[1]=='send':
        send(sys.argv[2])
    elif sys.argv[1]=='run':
        submit(sys.argv[2],sys.argv[3:])
