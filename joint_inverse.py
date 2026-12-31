from andes import pdf
import numpy as np, re
from PIL import Image,ImageOps
from scipy.optimize import linprog
def read():
    d=pdf()
    im=Image.open(__import__('io').BytesIO(d.extract_image(d[12].get_images()[1][0])['image'])).convert('L')
    print('LIQ image',im.size,d[12].get_image_rects(d[12].get_images()[1][0]))
    rect=d[12].get_image_rects(d[12].get_images()[1][0])[0]
    def cell(i,j):
        cx=[365,462,558,645,733,843,946,1032,1117,1202,1287][j]
        cy=round(62.5+i*25.58)
        return im.crop((cx-32,cy-11,cx+32,cy+11)).resize((168,56))
    from scipy.ndimage import label,find_objects
    def glyphs(i,j):
        a=np.asarray(cell(i,j))<150
        k,n=label(a,np.ones((3,3)))
        boxes=sorted([q for q in find_objects(k) if q[0].stop-q[0].start>=24 and q[1].stop-q[1].start>=5],key=lambda q:q[1].start)
        return [np.asarray(Image.fromarray((a[q]*255).astype('uint8')).resize((18,28)))/255 for q in boxes]
    # calibration glyph locations from Salocchi et al. (2020), table 2
    refs=[(1,0,1),(1,0,0),(1,3,0),(2,0,1),(3,0,0),(8,1,0),(3,5,0),(1,1,1),(8,0,0),(6,9,1)]
    refs[-1]=(8,8,0)
    bank=np.array([glyphs(i,j)[d] for i,j,d in refs])
    V=np.zeros((23,11));errors=[]
    for i in range(23):
        for j in range(11):
            gs=glyphs(i,j)
            if len(gs) not in (2,3):errors.append((i,j,len(gs)));continue
            v=0
            for glyph in gs:
                diff=((bank-glyph)**2).mean((1,2))
                v=10*v+int(np.argmin(diff))
            V[i,j]=v/10
    print('LIQ errors',len(errors),errors[:6])
    print('LIQ checks',V.sum(0).round(2).tolist(),np.argwhere(~np.isin(np.round(V*10)%10,[0,3,7])).tolist()[:12])
    assert not errors and abs(V.sum(0)-100).max()<.5
    return V


import numpy as np
from scipy.optimize import linprog
V=read()
print("LIQ composition check",len(V),np.linalg.matrix_rank(np.vstack([V[:,:8],np.ones(8)])),np.linalg.matrix_rank(np.vstack([V[13:16,:8],np.ones(8)])))

names=['bio','carbonate','all']
# Unit assignments from Fig. 8, mass fractions refer only to counted grains
ids=np.array([2,4,2,3,4,4,2,2])
def solve(X,y,err=None,objective=None):
    n=X.shape[1]
    if err is None:
        return linprog(np.r_[np.zeros(n),1],A_ub=np.c_[np.vstack([X,-X]),-np.ones(2*len(y))],b_ub=np.r_[y,-y],A_eq=np.r_[np.ones(n),0][None,:],b_eq=[1])
    return linprog(objective,A_ub=np.vstack([X,-X]),b_ub=np.r_[y,-y]+err,A_eq=np.ones((1,n)),b_eq=[1])

from itertools import combinations
def dist(W,keep):
    X=W[:,keep&(ids==2)]
    Y=W[:,keep&(ids==4)]
    Z=np.c_[X,-Y]
    n=Z.shape[1]
    Aeq=np.zeros((2,n+1));Aeq[0,:X.shape[1]]=1;Aeq[1,X.shape[1]:n]=1
    sol=linprog(np.r_[np.zeros(n),1],np.c_[np.vstack([Z,-Z]),-np.ones(2*len(Z))],np.zeros(2*len(Z)),Aeq,[1,1])
    assert sol.success
    return sol.fun
holes=np.repeat(np.arange(4),2)
for name,W in [('bio',V[[15]]),('carbonate',V[13:16]),('all',V)]:
    print('LIQ separation',name,dist(W[:,:8],ids>0),[round(dist(W[:,:8],holes!=i),3) for i in range(4)])
    L=[];U=[]
    for k in np.where(ids!=3)[0]:
        same=(holes!=holes[k])&(ids==ids[k]);other=(holes!=holes[k])&(ids!=3)&(ids!=ids[k])
        L.append(solve(W[:,:8][:,same],W[:,k]).fun)
        U.append(solve(W[:,:8][:,other],W[:,k]).fun)
    print('LIQ simultaneous',name,max(L),min(U),sum(np.array(L)<np.array(U)))
for count in [1,2]:
    def best(keep):
        return max((dist(V[list(ix),:8],keep),ix) for ix in combinations(range(23),count))
    print('LIQ design',count,best(ids>0))
    status=[]
    for hole in range(4):
        keep=holes!=hole
        delta,ix=best(keep)
        w=V[list(ix),:8]
        for j in np.where((~keep)&(ids!=3))[0]:
            diffs=[solve(w[:,keep&(ids==i)],w[:,j]).fun for i in [2,4]]
            status.append(0 if diffs[0]==diffs[1] else (1 if [2,4][np.argmin(diffs)]==ids[j] else -1))
    print('LIQ nested nearest',count,status.count(1),status.count(-1),status.count(0))
# Structural counterexamples: silent source count and feasibility of partial observations 
for n in [3,5,8]:
    from itertools import product
    states=np.array(list(product([0,1],repeat=n))) # 1 indicates triggered
    # first layer known to emit. Other layers may have zero transport.
    states=states[states[:,0]==1]
    H=np.arange(1,n+1) # synthetic thicknesses
    for b in range(n):
        def risk(ix):
            bins={}
            for z in states:
                bins.setdefault(tuple(z[list(ix)]),[]).append(H@z)
            return max(np.ptp(x) for x in bins.values())
        worst=min(risk(ix) for ix in combinations(range(1,n),b))
        assert worst==sum(sorted(H[1:])[:n-1-b])
    print('LIQ synthetic coverage passed',n)

for name,W in zip(names,[V[[15]],V[13:16],V]):
    X=W[:,:8]
    for i,y in enumerate(W[:,8:].T):
        gaps=[solve(X[:,mask],y).fun for mask in [ids>0,ids==2,ids!=2,ids==4]]
        print('LIQ fit',name,i+1,np.round(gaps,3).tolist())
        for err in [1,3,5,10]:
            p=(ids==2)*1.
            a=solve(X,y,err,p);b=solve(X,y,err,-p)
            print('LIQ bounds',name,i+1,err,np.round([a.fun,-b.fun],3).tolist() if a.success else 'reject')
    # test inclusion of actual held out core unit using other boreholes
    holes=np.repeat(np.arange(4),2)
    for eps in [1,3,5,10]:
        status=[]
        for k in np.where(ids!=3)[0]:
            choices=[v for v in [2,4] if solve(X[:,(holes!=holes[k])&(ids==v)],X[:,k]).fun<=eps+1e-9]
            status.append(0 if not choices else 1 if ids[k] not in choices else 2 if len(choices)==1 else 3)
        print('LIQ blind',name,eps,np.bincount(status,minlength=4).tolist())
