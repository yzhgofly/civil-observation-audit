import os
assert os.getenv('GITHUB_ACTIONS')=='true'
import numpy as np
from scipy.optimize import minimize_scalar
# Resistance coordinate y in [0,1.5]. Initial value 1 on y<.75, zero otherwise.
m=np.arange(1,65)
L=1.5
def response(x,t):
    y=x+min(x,.5)
    return np.dot(2*(1-np.cos(m*np.pi/2))/(m*np.pi)*np.exp(-(m*np.pi/L)**2*t),np.sin(m*np.pi*y/L))
for t in [.002,.01,.05,.1]:
    f=lambda x:response(x,t)-response(1-x,t)
    opt=minimize_scalar(lambda x:-f(x),bounds=(0,.5),method='bounded')
    print('LIQ mirror',t,'fixed',float(f(.2)),float(f(.25)),'witness',float(opt.x),float(-opt.fun),'center',f(.5))
# Vary split of step to maximize contrast for selected x, always with identical center histories
x=np.arange(1,500)/1000
y=np.arange(1,1500)/1000
basis=np.sin(2*np.pi*m[:,None]*x/L)-np.sin(np.pi*m[:,None]*(1.5-x)/L)
co=(2/(m*np.pi)*np.exp(-(m*np.pi/L)**2*.05))[:,None]*(1-np.cos(m[:,None]*np.pi*y/L))
R=basis.T@co
i,j=np.unravel_index(np.argmax(R),R.shape)
print('LIQ witness_grid',x[i],y[j],R[i,j])
