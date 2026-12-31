import os,numpy as np
from scipy.stats import qmc
from scipy.integrate import solve_ivp
assert os.getenv('GITHUB_ACTIONS')=='true'
# time scale = duration of one pulse. water and solids use separate units
lo=np.array([.4,1.5,.15,2,.4,2,0.05,.1,.3,0.2,1,0.5,0.1])
hi=np.array([1.,5.,.55,15,6,16,.8,4,6,6,14,4.,2.])
par=qmc.scale(qmc.Sobol(13,scramble=True,seed=410).random_base2(9),lo,hi).T
def params(mode):
    l,ratio,h,op,cl,g,trap,plug,wash,zcoef,lam,stock,z=par.copy()
    if mode=='fixed':op*=0
    if mode=='stay':cl*=0
    if mode=='clear':trap*=0;plug*=0
    if mode=='sealed':z*=0
    if mode=='filter':zcoef*=1
    if mode=='all_equal':lam[:]=1;zcoef[:]=1;trap*=0;plug*=0
    return [np.r_[l,l*ratio]]+[np.tile(v,2) for v in [h,op,cl,g,trap,plug,wash,zcoef,lam,stock,z]]
def rhs(y,J,p,mode):
    A,h,op,cl,g,trap,plug,wash,c,lam,S,z=p
    P,a,R,B,M,W=y
    Q=A*P;Z=z*P;G=g*a**3*P/(1+plug*B)
    # smooth saturation response, no discrete head switch
    o=op*(P**2/(P**2+h*h))*(1-a)-cl*a
    f=R/S
    L=lam*G*f
    loss=((0 if mode=='filter' else Q)+c*Z)*f+L
    blocked=trap*L-wash*G*B
    return np.array([J-Q-Z-G,o,-loss,blocked,loss-blocked,Q+Z+G])
def run(mode,step,gap=6):
    p=params(mode)
    Y=np.zeros((6,len(p[0])));Y[2]=p[-2]
    out=[];tot=0;err=0
    for J,d in [(1,1),(0,gap),(1,1),(0,30)]:
        for _ in range(round(d/step)):
            a=rhs(Y,J,p,mode);b=rhs(Y+.5*step*a,J,p,mode)
            c=rhs(Y+.5*step*b,J,p,mode);e=rhs(Y+step*c,J,p,mode)
            Y+=step/6*(a+2*b+2*c+e)
        out.append(Y.copy());tot+=J*d
        err=max(err,abs(Y[0]+Y[5]-tot).max(),abs(Y[2]+Y[3]+Y[4]-p[-2]).max())
        assert Y.min()>-1e-8 and Y[1].max()<=1+1e-8
    return np.array(out),err
def diff(x):return x[:,:512]-x[:,512:]
def report(mode,O,err):
    U=O[:,4];D=diff(U)
    d,e,f,g=D[0],D[1],D[2]-D[1],D[3]-D[1]
    for tol in [1e-5,.01,.05]:
        pos=(d>tol)&(e< -tol);neg=(d< -tol)&(e>tol)
        print('LIQ reversal',mode,tol,int(pos.sum()),int(neg.sum()),int(((f>tol)&(g< -tol)).sum()),int(((f< -tol)&(g>tol)).sum()),int(((d*f<0)&(abs(d)>tol)&(abs(f)>tol)).sum()))
    print('LIQ balance',mode,err,O[-1,0].max())
    return D
if __name__=='__main__':
    x,err=run('full',.01)
    y,err2=run('full',.005)
    D=report('full',y,err2)
    print('LIQ error',abs(x-y).max(),abs(diff(x[:,4])-D).max())
    p=params('full');errs=[]
    for i in range(0,1024,23):
        q=[v[i] for v in p];u=np.array([0.,0.,q[-2],0.,0.,0.])
        for r,(J,t) in enumerate([(1,1),(0,6),(1,1),(0,30)]):
            sol=solve_ivp(lambda _,u:rhs(u,J,q,'full'),[0,t],u,method='DOP853',rtol=1e-10,atol=1e-12)
            assert sol.success
            u=sol.y[:,-1]
            errs.append(abs(u-y[r,:,i]).max())
    print('LIQ DOP853',len(errs),max(errs))
    for mode in ['fixed','stay','clear','sealed','filter','all_equal']:
        report(mode,*run(mode,.01))
    for gap in [.5,2,30]:
        report('gap'+str(gap),*run('full',.01,gap))
    for sign in [1,-1]:
        score=np.minimum(sign*D[0],-sign*D[1])
        i=np.argmax(score)
        print('LIQ example',sign,int(i),par[:,i].round(5).tolist(),y[:,4,[i,i+512]].round(6).tolist(),y[:,0,[i,i+512]].round(6).tolist())
