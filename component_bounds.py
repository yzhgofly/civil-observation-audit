from pressure_hats import *
r=np.random.default_rng(26419)
stats={}
for i in range(60):
    gap=r.uniform(.35,1.8)
    k=np.full(M-1,.09)
    k[np.abs(abs(x[:-1]+w/2-3)-gap)<.16]/=100
    P=spectral(k,4)[0]
    init=r.uniform(0,H,11).repeat(11)
    for j,q in enumerate([k,np.full_like(k,.09)]):
        E,A=spectral(q,1)
        for m in [6,12,18]:
            for p in [0,.2,.5]:
                z=place(k,m,p)
                a=np.r_[0,(w/q).cumsum()]
                hats=np.array([np.interp(a,a[z],v) for v in np.eye(m)])
                U=w*hats
                L=np.diag(U.sum(1))@np.eye(M)[z]
                R=(E-np.eye(M))@P
                # true weighted storage and time-integrated stiffness term are opposite under null
                S=(L-U)@R
                B=np.diff(np.eye(m),axis=0)
                G=(B.T/np.diff(a[z]))@B
                F=G@A[z]@P+U@R
                # normalization per hat volume
                l=U.sum(1)
                s=H*np.maximum(S,0).sum(1)/l+.005
                f=(H*np.maximum(F,0).sum(1)+.0045*abs(G).sum(1))/l
                stats.setdefault((j,m,p),[]).append([s.max(),f.max(),max(abs(S@init)/l),max(abs(F@init)/l)])
for key,s in stats.items():print('LIQ error',key,np.median(s,0).round(6).tolist())
