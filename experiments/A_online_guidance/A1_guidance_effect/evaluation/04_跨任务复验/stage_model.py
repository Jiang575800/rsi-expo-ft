"""逐任务核验训练清单、策略张量和语言菜单。一次只加载一个冻结的单卡模型。"""
import os, sys, time, json
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(os.environ.get("GUIDE_ROOT", "/trisol/output/rsi-guide-single-1221"))
OUT = ROOT / "stage"
END = 1798030740
sys.path.insert(0, str(ROOT/"v1"))
import rsi_single as u
import sparse as s
from rsi_single import (CODE, SOURCES, ENGINE, MODULES, ASSETS, ASSET_ID, NORM,
                        checked, configure, require, check_lora, FrozenAgent)

REC = {
    1: ("rsi-holdout-1212/task1.json", u.MANIFEST, u.WEIGHTS, 250, "PUT"),
    2: ("rsi-task2-sol-1209/task.json", "40bf2568346127b847a0ceab5851fbd980e736b0324420e90ca40cc05be79e40",
        "4734929a02834b8e740a2afd67bdd33735ec5cd82daba56a140d4ce64a7b1832",250,"PUT"),
    5: ("rsi-next-task5-prep-1210/mixed-sft-holdout-30/task.json","a64fac1ee2cbcb14b88425ebb639dc78fb8d045b75d40617ed7f5c4b35c3a8ae",
        "4f6bb2073c25cd2ee58bd0bb74692bf9bd1bb4749203b361ec20e28fd5d8a47d",200,"CLOSE"),
    45: ("rsi-composite-freeze-1213/任务45/task.json","3d845d934f4a3a714fe859c4e9413de01de85f80e969fe2cf9eb56df748f64a8",
         "706b0e9ddcd08fffec496c823d46863ed39a18d9e5a51a5bf9c44cc26d453183",280,"STAGE_B"),
    63: ("rsi-composite-freeze-1213/任务63/task.json","5b4e555e51cf230c9cb7fdce8af94b94d70843b06b04011f9b8310c1917aa754",
         "106671bc6071367de6ceef35dff5ca50f4d61071f4629a8244697b3e45f70c10",240,"STAGE_A")
}
NEXT = {1:s.PUT, 2:"place the black bowl inside the open top drawer",
        5:"close the top drawer of the cabinet",45:"put the frying pan on the stove",
        63:"put the stacked black bowls in the tray"}


def settings(number):
    source, digest, weight, limit, sub = REC[number]
    path = ROOT.parent/source
    cfg, = json.loads(checked(path,digest))['tasks']
    require(cfg['task_id']==number and cfg['id']==f'libero90_task_{number}' and
            cfg['test_init_ids']==list(range(20,50)) and cfg['physics']=='native' and
            cfg['settle_steps']==10 and cfg['render_backend']=='egl' and
            cfg['eval_max_episode_steps']==limit, "初态或物理协议不符")
    if number==1:
        params=u.PARAMS
        require(cfg['main_command']==s.MAIN, "主令不符")
    else:
        target=path.parent.parent if number==5 else path.parent
        candidates=[d for d in target.glob('mixed-sft*') if (d/'complete.json').is_file()
                    and s._read(d/'complete.json')['sha256']==weight]
        d,=candidates
        receipt=s._read(d/'complete.json')
        params=Path(receipt['params'])
        require(receipt['steps']==1000 and params.is_dir() and params.is_relative_to(d), "权重路径不符")
        manifest=json.loads(checked(d/'manifest.json',receipt['manifest_sha256']))
        menu=manifest['data']['menu']
        require(menu[sub]==NEXT[number] and cfg['main_command']==menu['MAIN'], "训练子令或主令不符")
    cfg.update(fsdp_devices=1,render_gpu=0,infer_gpu=0,image_size=256,control_hz=20)
    return SimpleNamespace(**cfg), params, weight


def gate():
    if time.time()>=END-42 or (ROOT/'STOP').exists() or (OUT/'STOP').exists():
        raise SystemExit(0)


def stamp(event,**kw):
    v=dict(time=time.time(),event=event,pid=os.getpid(),**kw)
    s._atomic(OUT/'heartbeat.json',v,update=True)
    print(json.dumps(v,ensure_ascii=False),flush=True)


def build(number):
    task, PARAMS, WEIGHTS = settings(number)
    def factory():
        from expo_ft.env.libero_pro_adapter import LiberoProEnv
        env=LiberoProEnv(task,split="test",seed=42)
        if env.main_command!=task.main_command or env.max_episode_steps!=task.eval_max_episode_steps:
            env.close()
            raise ValueError("环境或主指令与原始清单不符")
        return env
    for root, files in ((CODE, SOURCES), (ENGINE, MODULES)):
        for name, digest in files.items():
            checked(root / name, digest)
    checked(ASSETS / ASSET_ID / "norm_stats.json", NORM)
    configure()
    import task1_zero_api as base
    from scripts.libero_v4.run import checkpoint_sha256

    print("正在校验混合 SFT 检查点", flush=True)
    require(checkpoint_sha256(PARAMS) == WEIGHTS, "冻结权重摘要不符")
    import jax
    import openpi.training.sharding as sh
    from configs.model.expo_ft_libero_v4_config import get_config
    from expo_ft.agents.vla.pi05 import Pi05Agent
    from expo_ft.utils.train_utils import build_pi05_config

    devices = jax.devices()
    require(len(devices) == 1 and devices[0].platform == "gpu", "JAX 未独占一个可见 GPU")
    cfg = get_config()
    require(cfg.pi05_lora and cfg.freeze_pi05_encoder and cfg.N == 8
            and cfg.pi05_config_name == "pi05_libero", "模型或采样设置变化")
    cfg.pi05_weight_loader_path = str(PARAMS)
    cfg.pi05_assets_dir = str(ASSETS)
    cfg.pi05_asset_id = ASSET_ID
    cfg.pi05_actor_warmup_steps = 0
    _, tc, size, _ = build_pi05_config(cfg)
    require(tc.weight_loader.require_complete and size == 224 and tc.model.action_horizon == 10
            and tc.model.paligemma_variant == "gemma_2b_lora"
            and tc.model.action_expert_variant == "gemma_300m_lora", "LoRA 配置不符")
    mesh = sh.make_mesh(1)

    def shard(*axes):
        return jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(*axes))

    init_key, rng = jax.random.split(jax.random.PRNGKey(42))
    actor, state, _ = Pi05Agent.initialize(
        tc, mesh, init_key, resume=False, data_sharding=shard(sh.DATA_AXIS),
        replicated_sharding=shard(), default_prompt=task.main_command,
        freeze_pi05_encoder=True, infer_device=devices[0],
    )
    actor.action_dim, actor.state_dim = 7, 8
    require(actor.data_config.norm_stats is not None, "归一化资产未加载")
    check_lora(state.params)
    agent = FrozenAgent(actor, actor.inference_state(state), rng)
    print("单卡冻结权重、LoRA 与归一化已核验", devices[0].device_kind, WEIGHTS, flush=True)
    return base, agent, factory


if __name__=='__main__':
    for n in REC:
        print(n,settings(n)[0].main_command,NEXT[n])
