"""第一阶段，先完成同轨迹等量选窗检验，后复核旧 B 同种子重训。"""
from dispatch import *

def plan():
    for s in (621,622,623):
        for arm in (('replay','relabel') if s%2 else ('relabel','replay')):
            yield f'coverage-{arm}-{s}','coverage',arm,s,HOME/'staged'
    yield 'repeat-replay-621','repeat','replay',621,OLD/'cache'

def run():
    originals()
    log('开始监督覆盖验证',total=900,repeat=150)
    build()
    errors=[]
    for spec in plan():
        try:group(*spec)
        except Exception:errors.append(spec[0])
    require(not errors,'待补齐的组 '+str(errors))
    log('监督覆盖组与重复组完成')

if __name__=='__main__':run()
