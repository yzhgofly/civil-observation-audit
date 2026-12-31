from cycle import get,arcs,limits,np
import random,collections
# Controlled offsets to copies of observations only. Outputs aggregate.
def diag(z):
    W,Y=arcs(z,.05)
    return round(limits(W)[0],4)
def scores(z):
    W,Y=arcs(z,.05)
    C=np.maximum(0,-(W+W.T)/4)
    vmax=np.max(C,axis=1)
    # One-year anomaly can share the top score with its partner: report fractional credit
    yearrange=[np.ptp([p[3] for p in z if p[0]==y]) for y in Y]
    # Pressure-free local check: largest absolute departure from nearby flow median in same month
    local={y:0. for y in Y}
    for m in range(1,13):
        a=sorted([(q,h,t) for t,k,q,h in z if k==m])
        for i,(x,h,t) in enumerate(a):
            candidates=sorted((abs(q-x)/x,g) for q,g,y in a if t!=y and max(q,x)<=1.25*min(q,x))
            if len(candidates)>=5:
                local[t]=max(local[t],abs(h-np.median([v for _,v in candidates[:5]])))
    return Y,np.array([yearrange,[local[y] for y in Y],vmax])
def rank(s,t):
    return np.array([float(np.sum(row>row[t]+1e-7))+.5*(1+np.sum(abs(row-row[t])<=1e-7)) for row in s])
def trial(st,z):
    rng=random.Random(96183)
    years=sorted(set(v[0] for v in z))
    test=[y for y in years if sum(t==y for t,*_ in z)>=8]
    if len(test)<8 or len(years)<15:
        print('AUDIT sparse',st,len(test));return
    chosen=rng.sample(test,8)
    stat=[]
    for delta in [3.,10.]:
        rr=[]
        for i,y in enumerate(chosen):
            target=rng.choice([k for k,p in enumerate(z) if p[0]==y])
            # same target for sign pair
            for sign in [-1,1]:
                v=z.copy();t,m,q,h=z[target];v[target]=(t,m,q,h+delta*sign)
                Y,s=scores(v)
                rr.append(rank(s,Y.index(y)))
        stat.append(np.mean(rr,axis=0).round(2).tolist())
    print('AUDIT rank',st,len(years),len(test),stat)
for st in ['07022000','06818000','05465500','06909000','06893000','06610000','07010000','06934500','07020500','01646500','01463500','09380000','05586100','06486000','03611500','06807000']:
    try:
        z=sorted(p for p in get(st) if 1980<=p[0]<2000 or 2005<=p[0]<2025)
        if st=='07022000':
            print('AUDIT scenario',len(z),sum(h>150 for t,m,q,h in z),len(set(t for t,m,q,h in z if h>150)&set(t for t,m,q,h in z if h<150)))
            for offset in [0.,280.,295.,299.7,300.,305.,320.]:
                print('AUDIT offset',offset,diag([(t,m,q,h-offset*(h>150)) for t,m,q,h in z]))
            continue
        trial(st,z)
    except AssertionError:raise
    except Exception as e:print('AUDIT error',st,type(e).__name__)
