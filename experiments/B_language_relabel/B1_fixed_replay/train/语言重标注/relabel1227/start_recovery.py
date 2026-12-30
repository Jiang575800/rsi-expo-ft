"""故障后的一次性接续，拒绝与存活的调度器、模型进程或锁持有者并行。"""
from deploy import *
if __name__=='__main__':
    code=r"""
f=work/'relabel1227'
assert hashlib.sha256((f/'recover_daemon.py').read_bytes()).hexdigest()==HASH
assert int((work/'supervisor.pid').read_text())==393545 and not (work/'RELEASE').exists()
assert all(not Path('/proc',str(i)).exists() for i in [393545,587338,592436])
assert not (work/'run-006.json.started').exists() and not (work/'run-007.json.started').exists()
assert 'No space left on device' in (work/'supervisor.log').read_text()
for cwd in Path('/proc').glob('[0-9]*/cwd'):
 try:
  if cwd.resolve().is_relative_to(work):raise RuntimeError('原实验仍有进程')
 except (OSError,RuntimeError) as e:
  if isinstance(e,RuntimeError):raise
lock=(root/'gpu2.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def gpu(kind,field):
 return subprocess.check_output(['nvidia-smi','--id=2',f'--query-{kind}={field}','--format=csv,noheader'],text=True).strip()
assert gpu('gpu','uuid')=='__RSI_GPU_2__' and not gpu('compute-apps','pid')
base='/trisol/output/rsi-task2-sol-1209/runtime'
env=dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES='2',MUJOCO_EGL_DEVICE_ID='2', EXPO_FSDP_DEVICES='1', PYOPENGL_PLATFORM='egl',MUJOCO_GL='egl',JAX_PLATFORMS='cuda', XLA_PYTHON_CLIENT_PREALLOCATE='false', JAX_ENABLE_COMPILATION_CACHE='false', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2', PYTHONDONTWRITEBYTECODE='1', GUIDE_OUTPUT=str(f), GUIDE_ROOT=str(root),RSI_RENDER_REPORT=str(f/'recovery/render.json'), PATH=base+'/env/bin:'+os.environ['PATH'],LD_LIBRARY_PATH=base+'/egl/lib:'+os.environ.get('LD_LIBRARY_PATH',''),__EGL_VENDOR_LIBRARY_FILENAMES=base+'/nvidia-user/10_nvidia.json')
(f/'recovery').mkdir()
logfile=Path('/tmp')/('rsi-relabel-1227-'+str(time.time_ns())+'.log')
with logfile.open('xb') as log:
 p=subprocess.Popen([base+'/env/bin/python','-B','-u','recover_daemon.py',str(lock.fileno())],cwd=f,env=env,pass_fds=(lock.fileno(),),stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
with (f/'recovery/local-log.txt').open('x') as fh:fh.write(str(logfile))
print(p.pid,logfile)
"""
    print(remote('HASH='+repr(sha(HERE/'recover_daemon.py'))+'\n'+code))
