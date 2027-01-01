from local_flux import *
def stats(seed,n):
    r=np.random.default_rng(seed+20)
    data=[]
    for k,f,b,faces,h,Q,V,noise,near,S in generator(seed,n,True):
        length=dx*np.array(list(map(len,b)))
        d=(V[-1]-V[0])/length[:,None]
        q=(Q.sum(0)+r.uniform(-.0005,.0005,(4,1))).reshape(2,2,2).sum(1)
        row=[]
        for m in [1,2,3,4,6,9]:
            y=[]
            for g in b:
                z=np.array_split(g,m)
                idx=np.array([l[len(l)//2] for l in z])
                weights=np.array(list(map(len,z)))/len(g)
                y.append(weights@(h[-1,idx]-h[0,idx]))
            y=np.stack(y)
            err=r.uniform(-.005,.005,(2,1))
            row.append([np.max(abs(y[:,0]-d[:,0])),*((y+err)-(q+.001)/length[:,None]-.005).max(0)])
        data.append(row)
    return np.array(data)
train=stats(467213,120);test=stats(3187,120)
cap=train[:,:,0].max(0)
for i,m in enumerate([1,2,3,4,6,9]):
    print('LIQ sparse',m,round(cap[i],6),round(test[:,i,0].max(),6),int((test[:,i,0]>cap[i]+1e-9).sum()),(test[:,i,1:]>1e-9).sum(0).tolist(),(test[:,i,1:]>cap[i]+1e-9).sum(0).tolist())
