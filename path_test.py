import memory_flow as m
import numpy as np
from scipy.stats import qmc
def calc(mode,cycles,step=.01):
    p=m.params(mode);S=p[-2];y=np.zeros((8,len(S)));y[2]=S
    def rhs(v,J):
        return np.vstack((m.rhs(v[:6],J,p,mode),p[-1]*v[0],p[4]*v[1]**3*v[0]/(1+p[6]*v[3])))
    out=[]
    for J,period in cycles:
        for _ in range(round(period/step)):
            a=rhs(y,J);b=rhs(y+step*a/2,J);c=rhs(y+step*b/2,J);d=rhs(y+step*c,J)
            y+=step*(a+2*b+2*c+d)/6
        out.append(y.copy())
    return np.array(out)
def flags(v,t=.01):
    a,b=m.diff(v[:,4])
    return (a>t)&(b< -t),(a< -t)&(b>t)
for seed in [410,722,1284]:
    m.par=qmc.scale(qmc.Sobol(13,scramble=True,seed=seed).random_base2(9),m.lo,m.hi).T
    run=[(1,1),(0,30)]
    v=calc('full',run)
    p=m.params('full');S=p[-2]
    T=v[:,5]+(p[8]-1)*v[:,6]+(p[9]-1)*v[:,7]
    mass=-S*np.expm1(-T/S)-v[:,3]
    assert abs(mass-v[:,4]).max()<1e-6
    print('LIQ formula',seed,abs(mass-v[:,4]).max())
    pos,neg=flags(v)
    print('LIQ baseline',seed,pos.sum(),neg.sum(),v[-1,0].max())
    for mode in ['fixed','clear','stay','sealed','filter','all_equal','nohydro','nodeposit','strong','weak','delayed','early']:
        base=m.par.copy()
        if mode=='nohydro':m.par[7]=0
        if mode=='nodeposit':m.par[6]=0
        if mode=='strong':m.par[2]*=2
        if mode=='weak':m.par[2]*=.5
        seq=run
        if mode=='delayed':seq=[(.5,.5),(1.5,.5),(0,30)]
        if mode=='early':seq=[(1.5,.5),(.5,.5),(0,30)]
        w=calc(mode,seq)[-2:]
        a,b=flags(w)
        print('LIQ paired',seed,mode,a.sum(),b.sum(),sum(neg&b),sum(neg&~b),sum(~neg&b))
        m.par=base
    # repeated loading after complete dissipation, isolate stored solids vs residual inventory
    for reset in ['none','B','R','both']:
        start=v[-1,:6].copy();start[4:]=0
        if reset in ['B','both']:start[3]=0
        if reset in ['R','both']:start[2]=S
        for _ in range(100):
            f=lambda u:m.rhs(u,1,p,'full')
            a=f(start);b=f(start+.005*a);c=f(start+.005*b);d=f(start+.01*c)
            start+=.01/6*(a+2*b+2*c+d)
        D=m.diff(np.stack((v[0,4],start[4])))
        print('LIQ reset',seed,reset,int(sum((abs(D).min(0)>.01)&(D.prod(0)<0))))
