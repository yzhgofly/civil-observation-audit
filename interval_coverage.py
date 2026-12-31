import os,itertools as it,numpy as np
assert os.environ.get('GITHUB_ACTIONS')=='true'
rng=np.random.default_rng(842101)
# Independent check via prefix states, masking and flipping bits
def direct(M,H,f,e):
    obs={}
    for j,v in enumerate(H):
        y=sum(1<<i for i in M if i<j)
        for erased in it.combinations(M,min(f,len(M))):
            z=y
            for i in erased:z&=~(1<<i)
            for k in [z]+([z^(1<<i) for i in M if i not in erased] if e else []):
                key=(erased,k)
                if key not in obs:obs[key]=[v,v]
                obs[key][1]=v
    return max(b-a for a,b in obs.values())
def greedy(H,t,r):
    M=set()
    for b in range(1,len(H)):
        left=[i for i in range(b) if H[b]-H[i]>t]
        if not left:continue
        I=list(range(b-1,max(left)-1,-1))
        if len(I)<r:return None
        for i in I:
            if len(M.intersection(I))>=r:break
            M.add(i)
    return len(M)
for f,e in [(0,0),(1,0),(0,1),(1,1)]:
    counts=[]
    for k in range(80):
        n=7;H=np.r_[0,np.cumsum(rng.integers(1,11,n))].tolist()
        R=[min(direct(m,H,f,e) for m in it.combinations(range(n),b)) for b in range(n+1)]
        for t in range(H[-1]+1):
            g=greedy(H,t,1+f+2*e)
            assert g==next((i for i,a in enumerate(R) if a<=t),None)
        counts.append([len(range(H[-1]+1)),R[2],R[3],R[-1],greedy(H,12,1+f+2*e) is None])
    print('LIQ verify',f,e,np.sum(counts,0).tolist(),np.mean(counts,0).tolist())
