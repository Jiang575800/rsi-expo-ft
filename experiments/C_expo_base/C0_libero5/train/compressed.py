"""对存入回放的归一化像素做可逆压缩。每帧检查还原后逐字节一致，保留所有样本与随机抽样顺序。"""
import os,sys
from protocol import *
def compact(parent):
    import numpy as np
    from flax.core import frozen_dict
    fields=('observations','next_observations')
    class Packed(parent):
        def __init__(self,example_observation,*a,**kw):
            need(example_observation.dtype==np.float32 or example_observation.dtype==np.uint8,'图像类型')
            self.compressed=example_observation.dtype==np.float32
            super().__init__(np.empty_like(example_observation,dtype=np.uint8),*a,**kw)
        def insert(self,item):
            if self.compressed:
                item=dict(item)
                for k in fields:
                    v=np.asarray(item[k])
                    b=np.rint(v*np.float32(255)).astype(np.uint8)
                    u=b.astype(np.float32)/np.float32(255)
                    need(v.dtype==np.float32 and v.tobytes()==u.tobytes(),'像素无法无损压缩')
                    item[k]=b
            super().insert(item)
        def sample(self,*a,**kw):
            batch=super().sample(*a,**kw)
            if not self.compressed:return batch
            d=dict(batch)
            for k in fields:
                if k in d:d[k]=d[k].astype(np.float32)/np.float32(255)
            return frozen_dict.freeze(d)
    return Packed
def verify():
    import numpy as np
    from faster.data import RoboImageReplayBuffer
    from faster.train_robo_utils import _sample_online_update_batch
    import jax
    img=np.arange(32*32*6,dtype=np.uint8).reshape(32,32,6).astype(np.float32)/255
    s=np.zeros(8,np.float32)
    a=np.zeros(70,np.float32)
    b=np.ones(10,np.float32)
    args=[img,a,s,9]
    kw=dict(example_valids=b,example_has_images=True,example_prompt='test')
    bufs=[cls(*args,**kw) for cls in (RoboImageReplayBuffer,compact(RoboImageReplayBuffer))]
    for buf in bufs:
        buf.seed(0)
        for i in range(15):
            buf.insert(dict(observations=np.roll(img,i,axis=0),next_observations=np.roll(img,i+1,axis=0),
                actions=a,states=s,next_states=s,prompt='test',rewards=float(i==5),masks=1.,dones=False,
                valids=b,has_images=True,next_has_images=True))
    for idx in range(3):
        out=[_sample_online_update_batch(buf,None,batch_size=32,utd_ratio=10,offline_ratio=0.,
                pi_image_shape=img.shape,rng=np.random.default_rng(0)) for buf in bufs]
        need(jax.tree.structure(out[0])==jax.tree.structure(out[1]),'批量树形异常')
        for l,r in zip(*[jax.tree.leaves(y) for y in out]):
            need(np.asarray(l).dtype==np.asarray(r).dtype and np.array_equal(l,r),'采样值不符')
    print('默认回放与无损回放的三批训练输入相同')
if __name__ == '__main__':
    verify()
