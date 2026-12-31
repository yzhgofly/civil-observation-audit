from check import get,match,statistics
import random,itertools
def bounds(a,b,lo,hi,rel=.05):
    # retain most restrictive edges for an ordered pair of calendar years
    L={};H={}
    for i,m,x,h in a:
        for j,n,y,g in b:
            if m!=n or max(x,y)>1.25*min(x,y):continue
            if max(x,y)<=lo and x*(1+rel)<=y*(1-rel):L[i,j]=min(L.get((i,j),1e8),round(g-h,5))
            if min(x,y)>=hi and y*(1+rel)<=x*(1-rel):H[i,j]=max(H.get((i,j),-1e8),round(g-h,5))
    return L,H
def solve(L,H,e=.1):
    if not L or not H:return None
    # scale so that c represents actual c - 2e
    H={k:round(v-4*e,6) for k,v in H.items()}
    x,y=min(L.values()),max(H.values())
    if x>=y:return 0
    keys={x,y}|{v for v in L.values() if x<v<y}|{v for v in H.values() if x<v<y}
    return min(match({k for k,v in L.items() if v<c}|{k for k,v in H.items() if v>c}) for c in keys)
def brute(L,H):
    for n in range(5):
        for s in itertools.combinations(range(8),n):
            if max([v for k,v in H.items() if not set(k)&set(s)]+[-1e5])-.4<=min([v for k,v in L.items() if not set(k)&set(s)]+[1e5])+1e-8:return n
r=random.Random(17034)
for _ in range(300):
    L,H=[{(i,j):r.randint(-6,6)/10 for i in range(4) for j in range(4,8) if r.random()<.4} for _ in range(2)]
    assert (solve(L,H) or 0)==brute(L,H)
print('AUDIT brute passed 300')
def placebo(a,lo,hi):
    L,H=bounds(a,a,lo,hi)
    rng=random.Random(9907)
    yy=sorted({x[0] for x in a})
    def calc(S):
        return solve(*[{k:v for k,v in D.items() if k[0] in S and k[1] not in S} for D in (L,H)])
    z=[calc(set(rng.sample(yy,len(yy)//2))) for _ in range(100)]
    z=sorted(v for v in z if v!=None)
    return [len(yy),len(z),sum(v>0 for v in z),statistics.median(z) if z else None,z[-1] if z else None]
for st in (['07010000','06934500','06893000','06610000','07020500','06818000','01646500','01463500','09380000','05465500'] if __name__=='__main__' else []):
    try:
        z=get(st)
        a=[x for x in z if 1980<=x[0]<2000]
        b=[x for x in z if 2005<=x[0]<2025]
        if min(len(a),len(b))<15:
            print('AUDIT sparse',st,len(a),len(b));continue
        qs=statistics.quantiles([x[2] for x in a],n=10)
        lo,hi=qs[2],qs[6]
        L,H=bounds(a,b,lo,hi)
        print('AUDIT year',st,len(a),len(b),len(L),len(H),[solve(L,H,e) for e in [.1,.5,1,2]],'swap',solve(*bounds(b,a,lo,hi)),'half', [solve(*bounds(a1,b1,lo,hi)) for a1,b1 in [([x for x in a if x[0]<1990],[x for x in b if x[0]<2015]),([x for x in a if x[0]>=1990],[x for x in b if x[0]>=2015])]],'split',placebo(a,lo,hi),placebo(b,lo,hi))
    except Exception as e:print('AUDIT error',st,type(e).__name__,str(e)[:50])
