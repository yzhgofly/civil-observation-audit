import os
assert os.getenv("GITHUB_ACTIONS")=="true"
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
from scipy.integrate import solve_ivp
H=1.15;n=240;t=np.linspace(0,1,65)
for seed in [61970,92461,338065]:
    rng=np.random.default_rng(seed)
    # randomized, asymmetric initial values; two external conductances
    Y=rng.uniform(.05,1.,(n,5))
    outer=rng.uniform(.045,.055,(n,2))
    rate=rng.uniform(.12,1.3,(n,2)); ratio=rng.uniform(.1,1.,(n,2))
    phase=rng.uniform(0,2*np.pi,n)
    def solve(amp):
        def fun(T,X):
            K=np.c_[outer[:,0],.01*(1+ratio*(1-np.exp(-rate*T))),outer[:,1]]
            q=-K*np.diff(X.reshape(n,5),axis=1)
            v=-np.diff(np.pad(q,((0,0),(1,1))),axis=1)
            v[:,2]+=amp*(1+.9*np.sin(2*np.pi*T+phase))
            return v.ravel()
        return solve_ivp(fun,(0,1),Y.ravel(),method="DOP853",rtol=1e-11,atol=1e-13,t_eval=t).y.T.reshape(-1,n,5)
    bias=rng.uniform(-1,1,(n,5)); drift=rng.uniform(-1,1,(n,5))
    read=rng.uniform(-1,1,(len(t),n,5));uerr=rng.uniform(-1,1,(n,2))
    for amp in [0,.004,.012,.024,.04]:
        X=solve(amp)
        assert abs((X[-1]-Y).sum(1)-amp).max()<1e-9
        counts=[]
        for e,d in [(.001,.003),(.0002,.0005)]:
            P=X+.002*bias+d*t[:,None,None]*drift+e*read
            delta=P[-1]-P[0]
            all5=delta.sum(1)-5*(2*e+d)
            mid3=delta[:,1:4].sum(1)-3*(2*e+d)
            for_cal=[]
            for step in (1,16):
                time=t[::step]
                edges=np.r_[0,.5*(time[1:]+time[:-1]),1]
                for a,ae,u0,ue in [(outer,0,Y[:,[0,4]]+.002*uerr,.002),
                                      (.05,.005,Y[:,[0,4]]+.002*uerr,.002),
                                      (.05,.005,H/2,H/2)]:
                    W=np.diff(np.exp(-(1-edges[:,None,None])*a),axis=0)
                    mass=1-np.exp(-a)
                    # Lipschitz of p under null. For non-nominal outer rate
                    # variation of parameters bounds terminal state discrepancy.
                    margin=mass*(.002+e+d+ue+H*(.055+.02)*step/128)+H*ae
                    inferred=(W*P[::step,:,[1,3]]).sum(0)-mass*u0
                    for_cal.append(mid3+(inferred-margin).sum(1))
                for parts in [1,10]:
                    best=np.full_like(outer,np.inf)
                    d0=P[::step,:,[1,3]]-(Y[:,[0,4]]+.002*uerr+.002)-(.002+e+d+H*.075*step/128)
                    for i in range(parts):
                        l=.045+.01*i/parts;h=l+.01/parts
                        wl=np.diff(np.exp(-(1-edges)*l))[:,None,None]
                        wh=np.diff(np.exp(-(1-edges)*h))[:,None,None]
                        best=np.minimum(best,np.minimum(wl*d0,wh*d0).sum(0))
                    for_cal.append(mid3+best.sum(1))
            flag=np.stack([all5]+for_cal)>1e-9
            if amp==0:assert not flag.any()
            counts.append(flag.sum(1).tolist())
        print("LIQ economy",seed,amp,counts)
