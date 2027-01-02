from joint_middle import np
from scipy.optimize import linprog
# Heat equation on [0,1], D=1/pi^2. Endpoints fixed, no source.
# Exact h(x,t)=sin(pi*x)exp(-t)+0.2 sin(3pi*x)exp(-9t)
for N in [128,1024,4096]:
    for T in [.8,1.6]:
        count=8;n=N
        s=(np.arange(n)+.5)/n
        w=4*s*(1-s);v=(8*s-4)/w.sum();w/=w.sum()
        time=(np.arange(count)[:,None]+s)*T/count
        for amp in [0,.2]:
            b0=np.exp(-time)-amp*np.exp(-9*time)
            a=c=np.zeros(count)
            b=b0@w;V=b0@v
            def floor(degree):
                # nuisance offset and linear drift, error normalized by combined norm
                P=np.column_stack([a-b,c-b,-V,np.ones(count),np.linspace(-1,1,count)])
                J=np.r_[P,-P]
                res=linprog([0]*5+[1],A_ub=np.c_[J,-np.ones(len(J))],b_ub=np.zeros(len(J)),A_eq=[[2,2,sum(abs(v)),0,0,0]],b_eq=[1],bounds=[(0,None)]*3+[(None,None)]*degree+[(0,0)]*(2-degree)+[(0,None)],method='highs')
                assert res.success
                return round(float(res.fun),5)

            print('LIQ truth',N,T,amp,'sign fails',int((b*V>0).sum()),'floors',[floor(k) for k in range(3)])
