import os
assert os.getenv("GITHUB_ACTIONS")=="true"
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
for seed in [8817,11236]:
    # Different initial-value family; random piecewise-constant initial data and
    # sudden top-hat increments. Neumann expansion at strictly positive sample ages.
    r=np.random.default_rng(seed)
    n=180
    L=r.uniform(7,15,n)
    J=np.arange(1,601)
    lam=(np.pi*J[None,:]/L[:,None])**2
    edges=np.linspace(0,1,17)
    B=2*np.diff(np.sin(np.pi*edges[:,None]*J),axis=0)/(np.pi*J)
    initial=r.uniform(.03,.89,(n,16))
    width=r.uniform(.02,.1,n)
    left=r.uniform(.05,.85,n)
    S=2*(np.sin(np.pi*(left+width)[:,None]*J)-np.sin(np.pi*left[:,None]*J))/(np.pi*J)
    rates=r.uniform(.045,.09,(n,20))
    clock=np.c_[np.zeros(n),np.cumsum(.5*rates,axis=1)]
    # jumps midway after 3,4 or 5, never exactly at an observation time
    idx=r.choice([6,8,10],size=n)
    birth=clock[np.arange(n),idx]+.25*rates[np.arange(n),idx]
    
    for m in [3,6,9,12,18,27]:
        grid=np.arange(m+1)/m
        F=np.sin(np.pi*grid[:,None]*J)/(np.pi*J)
        a,b=np.triu_indices(m+1,1)
        dist=grid[b]-grid[a]
        overlap=np.clip(grid[None,:]-left[:,None],0,width[:,None])
        overlap=overlap[:,b]-overlap[:,a]
        er=.005
        eh=r.uniform(-1,1,(n,4,m))
        eq=r.uniform(-1,1,(n,3,m+1))
        eq[:,:,0]=eq[:,:,-1]=0
        for amp in [0,.04,.14]:
            vals=[];flux=[]
            for i in [6,8,10,12]:
                A=clock[:,i//10]
                init=(initial@B)*np.exp(-lam*A[:,None])
                src=amp*S*np.exp(-lam*np.maximum(A-birth,0)[:,None])
                vals.append(initial.mean(1)[:,None]+(A>birth)[:,None]*amp*width[:,None]+m*((init+src*(A>birth)[:,None])@np.diff(F,axis=0).T))
                if i>6:
                    new=(A>birth)&(clock[:,i//10-1]<=birth)
                    # source contribution from sharp jump via exact spatial integral
                    through=prev-init+prior*(clock[:,i//10-1]>birth)[:,None]-src*(A>birth)[:,None]
                    q=through@F.T+amp*np.clip(grid[None,:]-left[:,None],0,width[:,None])*new[:,None]
                    q-=amp*width[:,None]*grid*new[:,None]
                    flux.append(q)
                prev,prior=init,src
            q=np.array(flux).transpose(1,0,2)
            v=np.array(vals).transpose(1,0,2)
            rec=np.diff(v,axis=1)/m+np.diff(q,axis=2)
            assert abs(rec.sum(1)-amp*np.diff(np.clip(grid[None,:]-left[:,None],0,width[:,None]))).max()<1e-10
            counts=[]
            for e,f in [(.005,.0001),(.005,.0005),(.01,.0001)]:
                ef=f*((a>0).astype(float)+(b<m))
                cap=2*e*dist+ef
                d=np.diff(v+e*eh,axis=1)/m+np.diff(q+f*eq,axis=2)
                c=np.concatenate([np.zeros((n,3,1)),d.cumsum(2)],axis=2)
                lb=c[:,:,b]-c[:,:,a]-cap
                assert (lb<=amp*overlap[:,None,:]+1e-9).all()
                counts.append([int((z>1e-9).sum()) for z in (lb.max((1,2)),(amp*overlap-2*cap).max(1),lb[:,:,dist>.999].max((1,2)))])
            print("LIQ balance",seed,m,amp,counts)
