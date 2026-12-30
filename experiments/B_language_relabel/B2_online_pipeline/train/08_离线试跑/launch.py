"""仅启动本实验一个计算进程。持有设备文件锁，程序退出即释放。"""
from pathlib import Path
import fcntl,os,subprocess as sp,sys
D=Path(__file__).resolve().parent
R=D.parent
BASE=Path('/trisol/output/rsi-task2-sol-1209/runtime')
os.umask(0o077)
job=sys.argv[1]
assert job in ('worker','learn') and D.name=='demo1228agents'
os.chdir(D)
lock=(D/'job.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
assert not (D/(job+'.done')).exists()
for dev,uuid in [('0','__RSI_GPU_0__'),('1','__RSI_GPU_1__')]:
    card=(R/f'gpu{dev}.lock').open('a')
    try:fcntl.flock(card,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:continue
    cmd=['nvidia-smi','-i',dev,'--format=csv,noheader,nounits']
    ident,mem=sp.check_output(cmd+['--query-gpu=uuid,memory.used'],text=True).strip().split(', ')
    assert ident==uuid
    if int(mem)<512 and not sp.check_output(cmd+['--query-compute-apps=pid']).strip():break
else:raise RuntimeError('等待空卡')
env=dict(os.environ,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=dev,MUJOCO_EGL_DEVICE_ID=dev,
    EXPO_FSDP_DEVICES='1',PATH=str(BASE/'env/bin')+':'+os.environ['PATH'],
    LD_LIBRARY_PATH=str(BASE/'egl/lib')+':'+os.getenv('LD_LIBRARY_PATH',''),
    __EGL_VENDOR_LIBRARY_FILENAMES=str(BASE/'nvidia-user/10_nvidia.json'),
    PYOPENGL_PLATFORM='egl',MUJOCO_GL='egl',JAX_PLATFORMS='cuda',XLA_PYTHON_CLIENT_PREALLOCATE='false',
    JAX_ENABLE_COMPILATION_CACHE='false',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',
    PYTHONDONTWRITEBYTECODE='1',GUIDE_ROOT=str(R),GUIDE_OUTPUT=str(D),RSI_RENDER_REPORT=str(D/(job+'-egl.json')))
with open(job+'.log','ab') as log:
    proc=sp.Popen([str(BASE/'env/bin/python'),'-B','-u',job+'.py'],stdin=sp.DEVNULL,
             stdout=log,stderr=sp.STDOUT,cwd=D,env=env,start_new_session=True,pass_fds=(lock.fileno(),card.fileno()))
    Path(job+'.pid').write_text(str(proc.pid))
    print(job,proc.pid,dev,uuid)
