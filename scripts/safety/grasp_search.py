import sys, itertools, numpy as np
sys.path.insert(0,'/home/leo/urgantry_sim/scripts/safety')
import run_scenarios as RS
from safety_filter import SafetyConfig
from multiprocessing import Pool
import build_urgantry as B
def trial(p):
    side,roll,pitch,ox,oy,oz,pre,dz_close=p
    RS.GRASP_ROLL,RS.GRASP_PITCH=roll,pitch
    sim=RS.Sim(mode='off',props=True,two_cubes=True,cfg=SafetyConfig(force_threshold=1e9))
    off=np.array([ox,oy,oz])
    R=RS.grasp_rotation(sim.m,sim.d,side)
    off_w = off if side=='right' else RS.MIRROR@off
    fl=RS.CUBE_POS[side]-R@off_w
    q_pre,_=RS.U.flange_ik(sim.m,sim.d,side,fl+[0,0,0.08],R)
    q_dn,e=RS.U.flange_ik(sim.m,sim.d,side,fl,R,q0=q_pre)
    q_up,_=RS.U.flange_ik(sim.m,sim.d,side,fl+[0,0,0.12],R,q0=q_dn)
    if e>1e-3: return p,None
    sim.place_arm(side,q_pre,pre); sim.run(0.5)
    blk='block' if side=='right' else 'block_left'
    sim.arms.set_target(side,q_dn); sim.run(2.0)
    B.set_hand(sim.m,sim.d,side,1.0); sim.run(1.5)
    sim.arms.set_target(side,q_up); sim.run(2.5)
    a=sim.arrays()
    lift=sim.d.body(blk).xpos[2]-B.BLOCK_REST_Z
    return p,(float(lift),float(np.linalg.norm(a[f'F_{side}'],axis=1).max()),float(a[f'finger_{side}'].max()))
if __name__=='__main__':
    side=sys.argv[1]
    grid=list(itertools.product([side],[-90,90],[-45,-50,-55,-60],[-0.03,-0.02,-0.01,0.0],[-0.045,-0.035,-0.025],[0.125,0.13,0.135,0.14],[0.3],[0]))
    with Pool(120) as pool: res=pool.map(trial,grid)
    res=[r for r in res if r[1]]
    ok=[r for r in res if r[1][0]>0.08]; ok.sort(key=lambda r:r[1][1])
    print(len(ok),'lifted of',len(res))
    for p,r in ok[:12]: print(p,np.round(r,3))
