import itertools as it
import numpy as np
import os
assert os.environ.get('GITHUB_ACTIONS')=='true'
rng=np.random.default_rng(80131)
n=7
S=np.array(list(it.product((0,1),repeat=n)))
A=list(it.combinations(range(n),2))
def spans(h,states):
    v=states@h
    return np.array([max(np.ptp(v[c==i]) for i in set(c))/2 for a,b in A for c in [2*states[:,a]+states[:,b]]])
def trial():
    h=rng.integers(1,11,n)
    order=rng.permutation(n)
    inv=sum((1-S[:,i])*S[:,j] for i,j in it.combinations(order,2))
    R=np.stack([spans(h,S[inv<=k]) for k in (0,1,2,12)])
    thick=A.index(tuple(sorted(np.argsort(-h,kind='stable')[:2])))
    z=(h.cumsum()-h/2)/h.sum()
    even=np.argmin([abs(z[a]-1/3)+abs(z[b]-2/3) for a,b in A])
    assert R[-1,thick]==min(R[-1])
    ix=[thick,even,*R.argmin(1)[:3]]
    return R[:,ix],R.min(1)
M,B=map(np.array,zip(*(trial() for _ in range(400))))
print('LIQ mean radius',M.mean(0).round(4).tolist(),B.mean(0))
print('LIQ worse than thick', (M>M[:,:,:1]).sum(0).tolist())
print('LIQ worse than even', (M>M[:,:,1:2]).sum(0).tolist())
print('LIQ strict wins vs thick', (M<M[:,:,:1]).sum(0).tolist())
print('LIQ strict wins vs even', (M<M[:,:,1:2]).sum(0).tolist())
# Repository digitizer and convex solver, no replacement of source records.
from endmember_stress import V,solve,ids
V=V*100/V.sum(0)
# Change one component by a common delivery factor then close to 100.
def assess(k):
    X=V[:,:8].copy()
    X[5]*=k
    X*=100/X.sum(0)
    return [[solve(Z,y).fun for Z in [X,X[:,ids!=2]]] for y in V[:,8:].T]
K=np.arange(50,201)/100
D=np.array([assess(k) for k in K])
L=D[:,:,0].max(1)
U=D[:,:,1].min(1)
for j in [50,np.argmin(L),np.argmax(U-L)]:
    print('LIQ delivery',K[j],D[j].round(4).tolist(),L[j],U[j])
print('LIQ feasible count',sum(L<U))
for i in range(3):
    train=np.delete(D[:,:,0],i,axis=1).max(1)
    j=min(range(len(K)),key=lambda j:(round(train[j],9),abs(K[j]-1)))
    print('LIQ held',i+1,K[j],train[j],D[j,i,0],D[50,i,0])
