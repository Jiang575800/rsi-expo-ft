"""小型候选和回放替身，只在本地 CPU 验证形状、共同抽样和评分。"""
import numpy as np
import jax,jax.numpy as jnp
from types import SimpleNamespace as NS

def scene():
    def qfn(params,x,act,p,sample_num):
        assert (x.shape,act.shape,p.shape,sample_num)==((5,3),(5,35),(5,8),10)
        return jnp.arange(10)[:,None]*.01+act.mean(axis=-1)[None,:]
    def predict(x,params,rng,train,num_samples):
        assert num_samples==4 and not train
        return jnp.array([.1,.4,.8,1.2])[:,None,None]*jnp.ones((4,10,7)),0.
    def unpack(obs,*a):
        return dict(critic_states=obs['state'][None,:],critic_obs=jnp.ones((1,3)))
    def pad(a):return jnp.pad(a,((0,0),(0,0),(0,25)))
    actor=NS(process_raw_inputs=unpack,sample_actions=predict,process_transformed_outputs=lambda c:c,
        model_config=NS(action_dim=32),input_transforms=None,input_model_transforms=None,_pad_actions=pad,
        prepare_batch_for_actor=lambda data:(jnp.zeros_like(pad(data['full_actions'])),pad(data['full_actions'])))
    model=NS(actor=actor,num_qs=10,num_min_qs=2,replan_steps=5,action_dim=7,resize_size=256,state_dim=8,
        critic_task_count=0,critic_camera_keys=('base','wrist'),_infer_cache=dict(actor_train_state=None,batch_encoder_params={},target_critic_params={}),
        batch_encoder=NS(apply_fn=None),target_critic=NS(apply_fn=qfn),data_sharding=jax.sharding.SingleDeviceSharding(jax.devices('cpu')[0]),data_augmentation_fn=lambda key,image:image)
    ds=dict(base=np.zeros((64,5,5,3),np.uint8),base_mask=np.zeros(64,bool),state=np.zeros((64,32)),
            actions=np.zeros((64,10,32)),tokenized_prompt=np.zeros((64,5)),tokenized_prompt_mask=np.zeros((64,5),bool))
    replay=NS(_preprocess_single_transition=lambda d:d,dataset_dict=ds,_gather_camera_keys=('base',))
    def encode(items,*a):
        return dict(full_actions=np.stack([x['actions'] for x in items]),image={'base':np.zeros((2,5,5,3))})
    return model,replay,encode
