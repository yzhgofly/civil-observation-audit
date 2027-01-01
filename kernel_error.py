import numpy as np,os
assert os.getenv("GITHUB_ACTIONS")=="true"
# Unit closed column, linear diffusivity one, initial head in [0,1].
# Exact initial cell averages and observation at cell centre.
def test(n,t,steps,m=512):
    j=np.arange(1,m+1);d=t/steps
    assert d*n*n<=.5
    c=(np.arange(n)+.5)/n
    y=j[:,None]*np.pi*c
    u=np.minimum(1,np.maximum(0,n*(1/3-c)+.5))
    u+=u[::-1].copy()
    ua=np.full(n,u.mean())
    a=np.pi**2*t
    exact=2/3+((2*np.sin(j*np.pi/3)*(1+(-1.)**j)/(j*np.pi))*np.exp(-a*j*j))@np.cos(y)
    lam=1-4*n*n*d*np.sin(j[:n-1]*np.pi/(2*n))**2
    ua+=((2/n)*(np.cos(y[:n-1])@u)*lam**steps)@np.cos(y[:n-1])
    # Continuum kernel less piecewise-constant grid kernel, integrated by parts (no quadrature).
    # For all h0 in [0,1] and zero net kernel mass, half L1 <= half L2.
    e=np.exp(-a*j[:n-1]**2)
    cross=np.sinc(j[:n-1]/(2*n))
    # full cross includes continuum high modes, move high modes out via triangle.
    low=np.sqrt(np.sum(2*np.cos(y[:n-1])**2*((e-lam**steps*cross)**2+(lam**steps)**2*(1-cross**2))[:,None],axis=0))
    tail=(2*np.exp(-2*a*n*n)/(1-np.exp(-2*a*(2*n+1))))**.5
    bound=.5*(low+tail)
    assert np.all(abs(ua-exact)<=bound+1e-10)
    mid=n//2
    print("LIQ kernel",n,t,round(float(exact[mid]-ua[mid]),8),round(float(bound[mid]),8),round(float(abs(ua-exact).max()),7),round(float(bound.max()),7))
for n in [9,27,45,135]:
    for t in [.005,.05,.2]:test(n,t,int(np.ceil(100*n*n*t)))
