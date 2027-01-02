import os,numpy as np
assert os.getenv('GITHUB_ACTIONS')=='true'
p=np.pi/2
def clip(P,a,b,c):
    R=[]
    x,y=P[-1];u=a*x+b*y-c
    for X,Y in P:
        v=a*X+b*Y-c
        if (u>0)!=(v>0):
            t=u/(u-v);R.append((x+t*(X-x),y+t*(Y-y)))
        if v<=0:R.append((X,Y))
        x,y,u=X,Y,v
    return R
def matrix(k,K,d,D,t):
    lo=[];hi=[]
    for i,j in zip(t,t[1:]):
        lo.append([np.exp(-K*m*m*(D+i))*(-np.expm1(-k*m*m*(j-i)))/(m*p) for m in [1,3]])
        hi.append([np.exp(-k*m*m*(d+i))*(-np.expm1(-K*m*m*(j-i)))/(m*p) for m in [1,3]])
    lo.extend([[-np.expm1(-k*d*m*m)/(m*p) for m in [1,3]],[np.exp(-K*D),-np.exp(-9*k*d)]])
    hi.extend([[-np.expm1(-K*D*m*m)/(m*p) for m in [1,3]],[np.exp(-k*d),-np.exp(-9*K*D)]])
    return np.array(lo),np.array(hi)
def thickness(P):
    a,b=np.array(P).T
    x=np.zeros_like(a);y=np.ones_like(a)
    for _ in range(40):
        z=(x+y)/2
        q=a*np.sin(p*z)+b*np.sin(3*p*z)>=1
        x=np.where(q,x,z);y=np.where(q,z,y)
    return np.round([1-y.max(),1-x.min(),(a-b).min(),(a-b).max()],6).tolist()
def test(t,kind,eps):
    obs=matrix(1.3,1.3,.17,.17,t)[0]@[1.12,.08]
    L=obs-eps;H=obs+eps
    if 'P' not in kind:L[-1],H[-1]=-10,10
    if 'C' not in kind:
        if 'S' in kind:L[-2]/=2;H[-2]*=2
        else:L[-2],H[-2]=-10,10
    def feasible(k,K,d,D):
        lo,hi=matrix(k,K,d,D,t)
        P=[(.6,0),(1.4,0),(1.4,1.4/9),(.6,.6/9)]
        for (a,b),(A,B),l,h in zip(lo,hi,L,H):
            P=clip(P,a,b,h+1e-13)
            if not P:return []
            P=clip(P,-A,-B,-l+1e-13)
            if not P:return []
        return P
    boxes=[(.5,4.,0.,.3)]
    inner=feasible(1.3,1.3,.17,.17)
    for level in range(1,9):
        nxt=[];outer=[]
        for k,K,d,D in boxes:
            for i,j in [(k,(k+K)/2),((k+K)/2,K)]:
                for a,b in [(d,(d+D)/2),((d+D)/2,D)]:
                    P=feasible(i,j,a,b)
                    if P:
                        nxt.append((i,j,a,b));outer+=P
                        if level==8:inner+=feasible((i+j)/2,(i+j)/2,(a+b)/2,(a+b)/2)
        boxes=nxt
    print('LIQ box',len(t)-1,kind,eps,len(boxes),thickness(outer),thickness(inner))
print('LIQ truth',thickness([(1.12,.08)]))
for t in [[0,1/3,1],[0,.25,.5,.75,1]]:
    for kind in ['plain','S','P','SP','C','CP']:test(t,kind,.001)
for e in [.0001,.005]:test([0,.25,.5,.75,1],'CP',e)
