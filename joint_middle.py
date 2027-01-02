from drain_schema import read
import numpy as np
from concurrent.futures import ThreadPoolExecutor
def load(id):
    for name,w in read([id]):
        rows=w['test data'].iter_rows(values_only=True)
        head=[next(rows) for _ in range(23)]
        labels=[str(s).strip().lower().replace('ppt ','ppt') for s in head[21]]
        ch=['ppt1','ppt2','ppt3','ppt4']
        geom={}
        for row in head[8:20]:
            for j,s in enumerate(row):
                if str(s).strip().lower().replace('ppt ','ppt') in ch+['model base','free ground surface']:
                    vals=[v for v in row[j+1:] if isinstance(v,(float,int))]
                    if vals:geom[s.strip().lower().replace('ppt ','ppt')]=vals[0]
        print('LIQ geometry',id,list(geom.keys()),[round(geom.get('ppt'+str(i),0)-geom.get('ppt'+str(i+1),0),6) for i in range(1,4)],'channels',[s for s in labels if s.startswith('ppt')])
        assert all('kpa' in str(head[22][labels.index(k)]).lower() for k in ch)
        idx=[0,labels.index('acc1')]+[labels.index(k) for k in ch]
        a=np.asarray([[r[j] for j in idx] for r in rows if isinstance(r[0],(int,float))],float)
        assert np.isfinite(a).all() and np.all(np.diff(a[:,0])>0)
        x=a[:,1:]-np.median(a[:500,1:],axis=0)
        energy=np.cumsum(x[:,0]**2);energy/=energy[-1]
        return geom,x,energy
def study(id):
    try:
        geom,x,E=load(id)
        r=np.array([geom['ppt'+str(i)] for i in range(1,5)])
        d=-np.diff(r)
        assert min(d)>0
        # Withhold ppt3. Compare time-weighted means. Each trial uses visible data only.
        for cut in [.95,.99,.999]:
            i=np.searchsorted(E,cut)
            size=min(8000,(len(x)-i)//8*8)
            assert size>=800
            N=size//8
            t=(np.arange(N)+.5)/N
            w=4*t*(1-t);w/=w.sum()
            v=(8*t-4)/(4*t*(1-t)).sum()
            def means(col):
                z=x[i:i+size,col].reshape(8,N)
                return z@w,z@v
            a,da=means(1);b,db=means(2);c,dc=means(4)
            base=b+(c-b)*d[1]/(d[1]+d[2])
            quad=base+(b-a-(c-b)*d[0]/(d[1]+d[2]))*d[1]*d[2]/(d[0]*sum(d))
            # zero flux at base, half cell. Shared inverse diffusivity scaled by block duration.
            l=d[0]*(.5*d[0]+geom['model base']-r[0])
            B=np.dot(da,b-a)/(l*max(1e-20,np.dot(da,da)))
            beta=max(0,B)
            phys=b+d[1]*((b-a)/d[0]+.5*(d[0]+d[1])*beta*db)
            # hypothetical no-source parabolic middle node gives sign of departure from chord
            pred=base+.5*d[1]*d[2]*beta*(db*d[2]+dc*d[1])/(d[1]+d[2])*(-1)
            actual,dy=means(3)
            mae=lambda y:round(np.mean(abs(y-actual)),4)
            # relaxation for unknown constant nonnegative rate coefficients
            # V=y2*a+y4*b-y3*(a+b). Divide by 1+a+b.
            from scipy.optimize import linprog
            def floor(common):
                P=np.column_stack([b-actual,c-actual,-dy])
                H=[[1,1,1,0]]
                if common:H.append([d[1],-d[2],0,0])
                J=np.r_[P,-P]
                res=linprog([0,0,0,1],A_ub=np.c_[J,-np.ones(len(J))],b_ub=np.zeros(len(J)),A_eq=H,b_eq=[1,0][:len(H)],bounds=(0,None),method='highs')
                assert res.success
                return float(res.fun/max(2,sum(abs(v))))
            print('LIQ score',id,cut,*[float(mae(y)) for y in [base,quad,phys,pred]],round(floor(True),5),round(floor(False),5))
            if False:print('LIQ hidden',id,cut,int(B>0),[mae(y) for y in [base,quad,phys,pred]],'violations',int(((actual-base)*dy>1e-10).sum()),'outside',int(((actual-b)*(actual-c)>0).sum()))
    except Exception as e:print('LIQ failure',id,type(e).__name__,str(e)[:65])
if __name__=='__main__':
    with ThreadPoolExecutor(3) as pool:list(pool.map(study,['03','02','04','05','06','07','08','09']))
