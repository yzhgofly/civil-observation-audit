from joint_middle import load,np,ThreadPoolExecutor
from scipy.optimize import linprog
def study(id):
    geom,x,E=load(id)
    for cut in [.95,.99,.999]:
        i=np.searchsorted(E,cut)
        results=[]
        for count,sk in [(8,1),(8,4),(16,1)]:
            size=min(8000,(len(x)-i)//(count*4)*(count*4))
            y=x[i:i+size,2:5].reshape(count,-1,sk,3).mean(2)
            n=y.shape[1]
            t=(np.arange(n)+.5)/n
            w=4*t*(1-t);v=(8*t-4)/w.sum();w/=w.sum()
            a,b,c=np.einsum('i,kij->jk',w,y)
            V=y[:,:,1]@v
            def floor(degree):
                # nuisance offset and linear drift, error normalized by combined norm
                P=np.column_stack([a-b,c-b,-V,np.ones(count),np.linspace(-1,1,count)])
                J=np.r_[P,-P]
                res=linprog([0]*5+[1],A_ub=np.c_[J,-np.ones(len(J))],b_ub=np.zeros(len(J)),A_eq=[[2,2,sum(abs(v)),0,0,0]],b_eq=[1],bounds=[(0,None)]*3+[(None,None)]*degree+[(0,0)]*(2-degree)+[(0,None)],method='highs')
                assert res.success
                return round(float(res.fun),5)
            results.append([floor(z) for z in [0,1,2]])
        print('LIQ drift',id,cut,results)
with ThreadPoolExecutor(3) as pool:list(pool.map(study,['02','03','04','05','06','07','08','09']))
