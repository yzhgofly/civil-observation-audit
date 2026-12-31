from cycle import get,arcs,limits,np
for st in ['07022000','06818000','05465500','06909000','06893000','06610000']:
    z=[p for p in get(st) if 1980<=p[0]<2000 or 2005<=p[0]<2025]
    W,yy=arcs(z,.05)
    V=-(W+W.T)/4
    bi,bj=np.unravel_index(V.argmax(),V.shape)
    print('AUDIT peak',st,yy[bi],yy[bj],V.max())
    for y in sorted(set([yy[bi],yy[bj]])):
        F=[h for i,m,q,h in z if i==y]
        print('AUDIT annual',st,y,len(F),[round(v,2) for v in np.percentile(F,[0,10,50,90,100])],sum(h>100 for h in F))
    def cut(A):
        return max(0.,np.max(A))
    def contrast(V,ys):
        n=sum(x<2000 for x in ys)
        return cut(V[:n,n:])-max(cut(V[:n,:n]),cut(V[n:,n:]))
    drop=[]
    for k,y in enumerate(yy):
        A=np.delete(np.delete(V,k,axis=0),k,axis=1)
        drop.append((round(cut(A),4),round(contrast(A,yy[:k]+yy[k+1:]),4),y))
    print('AUDIT influence',st,round(contrast(V,yy),4),min(drop),min(drop,key=lambda x:x[1]),max(drop,key=lambda x:x[1]))
    for cutoff in [50,100,150]:
        f=[p for p in z if -50<p[3]<cutoff]
        if len(f)<len(z):
            D,Y=arcs(f,.05)
            print('AUDIT sensitivity only',st,cutoff,len(z)-len(f),round(limits(D)[0],4))
