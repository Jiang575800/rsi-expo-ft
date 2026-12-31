"""C0 运行配置。源码和权重放在外部，训练记录写入独立目录。"""
from pathlib import Path
import json, os, hashlib, time, sys, shlex

X = Path(__file__).resolve().parent
PLAN = json.loads((X / "experiment.json").read_bytes())
SOURCES = json.loads((X / "sources.json").read_bytes())
ROOT = Path(os.environ.get("C0_ROOT", ".")).expanduser().resolve()
OUTPUT = Path(os.environ.get("C0_OUTPUT", "c0-output")).expanduser().resolve()
BASE = ROOT / "pi05_libero"
SIM = ROOT / "LIBERO"
PY = Path(sys.executable)
SRC = Path(os.environ.get("C0_EXPO_ROOT", ROOT / "faster_vla")).expanduser().resolve()
NAMES = {int(t): item["name"] for t, item in PLAN["tasks"].items()}
STOPS = {int(t): n for t, n in PLAN["stops"].items()}
SEED = PLAN["seed"]

def need(ok,msg):
    if not ok:raise RuntimeError(msg)
def load(p):return json.loads(p.read_bytes())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v,once=False):
    tmp=p.with_name(p.name+f'.tmp-{os.getpid()}-{time.time_ns()}')
    with tmp.open('x') as f:
        json.dump(v,f,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    if once:need(not p.exists(),p.name+' 已存在')
    os.replace(tmp,p)

def run(t):
    return OUTPUT / "runs" / f"t{t}"


def env(g=None):
    paths = [SRC, SRC/"openpi/src", SRC/"openpi/packages/openpi-client/src",
             SIM, ROOT/"lerobot", X]
    return dict(os.environ, PATH=str(PY.parent)+os.pathsep+os.environ["PATH"],
        PYTHONPATH=os.pathsep.join(map(str, paths)),
        C0_ROOT=str(ROOT), C0_EXPO_ROOT=str(SRC), C0_OUTPUT=str(OUTPUT),
        PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1", PYTHONUNBUFFERED="1",
        PYTHON_DOTENV_DISABLED="1", WANDB_MODE="disabled", WANDB_DISABLED="true",
        HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
        MUJOCO_GL="egl", MUJOCO_EGL_DEVICE_ID=str(0 if g is None else g),
        PYOPENGL_PLATFORM="egl", PYNPUT_BACKEND="dummy",
        REPO_ROOT=str(OUTPUT), OPENPI_DATA_HOME=str(ROOT/"openpi-cache"), MPLBACKEND="Agg",
        CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="" if g is None else str(g),
        JAX_PLATFORMS="cpu" if g is None else "cuda", XLA_PYTHON_CLIENT_PREALLOCATE="false",
        XLA_PYTHON_CLIENT_MEM_FRACTION=".94", JAX_ENABLE_COMPILATION_CACHE="false",
        TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2", MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1", NUMBA_NUM_THREADS="1")


def argv(t):
    file=SRC/'scripts/libero/run_plain_expo_libero.sh'
    text=file.read_text().split('python scripts/libero/train_robo_libero_bridge_entry.py ',1)[1]
    args=shlex.split(text.replace('\\\n',' '))
    need(args.pop()=='$@','启动器尾部变化')
    flags={a.split('=',1)[0]:a.split('=',1)[1] for a in args}
    need(len(flags)==len(args) and flags['--max_steps']=='100000' and flags['--config.filter_enabled']=='False','启动器参数变化')
    flags.update({'--libero_repo_path':str(SIM),'--libero_python':str(PY),
        '--config.pi05_checkpoint_params_path':str(BASE/'params'),'--libero_task_id':str(t),
        '--seed':str(SEED),'--max_steps':str(STOPS[t]),'--log_dir':str(run(t)/'official'),
        '--wandb_log_code':'False','--tqdm':'False','--skip_initial_eval':'False',
        '--project_name':'libero-plain-local'})
    return ['train_robo_libero_bridge_entry.py']+[k+'='+v for k,v in flags.items()]


def validate(f,t):
    for key,v in dict(env_name='libero_90',libero_task_id=t,seed=SEED,libero_replan_steps=10,
        eval_interval=2000,eval_episodes=20,libero_eval_seed_offset=1,libero_eval_reset_index=-1,
        initial_policy_rollout_episodes=0,offline_ratio=0.,pretrain_steps=0,start_training=0,
        eval_before_pretrain=True,skip_initial_eval=False,batch_size=32,utd_ratio=10,num_updates=3,
        online_replay_capacity=80000,online_rollout_episodes_per_update=1,max_steps=STOPS[t]).items():
        need(getattr(f,key)==v,'主配置 '+key)
    for key,v in dict(pi05_config_name='pi05_libero_lora',train_pi05_actor=True,freeze_pi05_encoder=False,
        train_pi05_action_expert_only=False,filter_enabled=False,filter_at_eval=False,N=8,ne_samples=8,ne_samples_train=8,
        critic_lr=1e-4,actor_lr=1e-4,pi05_actor_peak_lr=2.5e-5,pi05_actor_warmup_steps=500,pi05_sample_steps=10,
        pi05_checkpoint_params_path=str(BASE/'params'),T=10,r_action_scale=.2,chunk_window_mode='sliding').items():
        need(getattr(f.config,key)==v,'模型配置 '+key)
