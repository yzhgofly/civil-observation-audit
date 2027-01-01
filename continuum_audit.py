import os,numpy as np
assert os.environ.get("GITHUB_ACTIONS")=="true"
t=.05
j=np.arange(1,25)
exact=2/3+np.sum(2*np.sin(2*np.pi*j/3)/(np.pi*j)*(-1.)**j*np.exp(-4*j*j*np.pi**2*t))
print('LIQ continuum',exact)
for n in (9,27,45,135):
    x=(np.arange(n)+.5)/n
    u=((x<1/3)|(x>2/3)).astype(float)
    steps=int(np.ceil(100*n*n*t))
    for it in range(steps):
        u+=t/steps*n*n*np.diff(np.pad(u,1,mode='edge'),n=2)
    print('LIQ mesh',n,steps,u[n//2],exact-u[n//2])
def w(h):return h+.3*h*h
for count in (2,5,10,20,100):
    # all cells observed, column length 1, initial h=.2, total injection .2
    p=w(.21);r=p;A=B=0.
    for i in range(1,count+1):
        h=2*(w(.2)+.2*i/count)/(1+np.sqrt(1+1.2*(w(.2)+.2*i/count)))
        l=w(h-.01);u=w(h+.01)
        A+=max(l-r,0);B+=max(l-p,0)
        r=u;p=np.clip(p,l,u)
    print('LIQ reset vs projection',count,round(A,7),round(B,7))
    assert B<=.2+1e-8
