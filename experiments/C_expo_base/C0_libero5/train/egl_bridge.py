"""用于 robosuite 1.4.1 + PyOpenGL 3.1.7。用单元素 EGLConfig 数组传出句柄。"""
import inspect,sys,textwrap
from protocol import *
def compat():
    from robosuite.renderers.context import egl_context as m
    s=textwrap.dedent(inspect.getsource(m.EGLGLContext.__init__))
    for a,b in [('config = EGL.EGLConfig()','config = (EGL.EGLConfig * config_size)()'),
                ('ctypes.byref(config), config_size, num_configs','config, config_size, num_configs'),
                ('eglCreateContext(EGL_DISPLAY, config,','eglCreateContext(EGL_DISPLAY, config[0],')]:
        need(s.count(a)==1,a)
        s=s.replace(a,b)
    d={}
    exec(compile(s,'<EGLConfig 数组兼容>', 'exec'),vars(m),d)
    m.EGLGLContext.__init__=d['__init__']
if __name__=='__main__':
    compat()
    if sys.argv[1:]==['smoke']:
        import numpy as np
        from scripts.libero.libero_runtime import create_libero_runtime
        sim=create_libero_runtime(repo_path=str(SIM),variant='libero',suite_or_group='libero_90',
            task_id=29,bddl_root='',init_root='',image_flip_mode='',num_steps_wait=10)
        try:
            sim.seed(1);sim.set_reset_index(20)
            s=sim.reset()
            v=sim.pi_observation(s)['obs']
            need(v.shape==(256,256,6) and np.isfinite(v).all() and v.max()>v.min(),'渲染失败')
            print('渲染通过',os.environ['MUJOCO_EGL_DEVICE_ID'],v.shape,flush=True)
        finally:sim.close()
    else:
        from scripts.libero.libero_env_server import main
        main()
