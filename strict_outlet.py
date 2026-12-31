import memory_flow as m
import numpy as np
from scipy.stats import qmc
def test(seed,mode,e,j2,stock=1):
    m.par=qmc.scale(qmc.Sobol(13,scramble=True,seed=seed).random_base2(9),m.lo,m.hi).T
    p=m.params('full')
    A,h,o,d,g,n,b,w,c,l,S,z=p
    S=S*stock
    y=np.zeros((6,len(A)));y[2]=S
    def f(y,J):
        P,a,R,B,M,W=y
        Q=A*P;Z=z*P;G=g*a**3*P/(1+b*B)
        L=l*np.maximum(G-e,0)*R/S
        U=L+((Q if mode=='full' else 0)+(c*Z if mode!='crack' else 0))*R/S
        V=n*L-w*G*B
        return np.array([J-Q-Z-G,o*P**2/(P**2+h*h)*(1-a)-d*a,-U,V,U-V,Q+Z+G])
    out=[]
    for J,t in [(1,1),(0,30),(j2,1)]:
        for _ in range(t*100):
            u=f(y,J);v=f(y+.005*u,J);s=f(y+.005*v,J);t4=f(y+.01*s,J)
            y+=.01/6*(u+2*v+2*s+t4)
        assert abs(y[2]+y[3]+y[4]-S).max()<1e-7
        out.append(y[4]/S)
    D=m.diff(np.array(out))
    a,b,c=D[0],D[1],D[2]-D[1]
    def count(t):
        return [int(sum((a>t)&(b< -t))),int(sum((a< -t)&(b>t))),int(sum((abs(a)>t)&(abs(c)>t)&(a*c<0)))]
    print('LIQ strict',seed,mode,e,j2,stock,count(.001),count(.01),count(.05))
for seed in [410,722,1284]:
    for mode,e,j2,stock in [('full',0,1,1),('filter',0,1,1),('crack',0,1,1),('crack',.05,.6,1),('crack',.05,.6,10)]:
        test(seed,mode,e,j2,stock)
