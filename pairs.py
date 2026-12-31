from cycle import arcs,limits,get,np
from check import match
for st in ['06818000','05465500','07010000','06934500','06893000','06610000','07020500','01646500','01463500','09380000','05586100','06909000','06486000','07022000','03611500','06807000']:
    try:
        z=[p for p in get(st) if 1980<=p[0]<2000 or 2005<=p[0]<2025]
        for r in [.05,.075]:
            W,yy=arcs(z,r)
            n=sum(y<2000 for y in yy)
            if n==0 or n==len(yy):continue
            E=max(limits(W[:n,:n])[0],limits(W[n:,n:])[0])
            V=-(W[:n,n:]+W[n:,:n].T)/4
            C=max(0.,V.max())
            Q=[match(list(map(tuple,np.argwhere(V>E+delta+1e-7)))) for delta in [0,.1,.5]]
            print('AUDIT robust',st,r,len(z),'coverage',np.isfinite(V).sum(),'inside cross del0 del.1 del.5',round(E,4),round(C,4),*Q)
    except AssertionError:raise
    except Exception as e:print('AUDIT error',st,type(e).__name__)
