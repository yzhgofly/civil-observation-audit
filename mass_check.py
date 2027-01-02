import os,io,requests,openpyxl
assert os.getenv('GITHUB_ACTIONS')=='true'
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
# exact normalized mass, fixed incompressible solid volume
n0=.38; A=.00998; C=.01; f=.00002/n0
def n(e):return (n0-e)/(1-e)
def k(t,e,r):return .01*(2-np.exp(-r*t))*(n(e)/n0)**3*((1-n0)/(1-n(e)))**2
def rhs(t,y):
    u,p,h=y
    e=A*(.7-h)
    q=k(t,e,.5)*(h-p)
    a=.05*(p-u)
    return a,q-a,-2*C*q/(np.exp(f*(h-.7))*(A+f*(n0-e)))
for j in [1001,4001]:
    t=np.linspace(0,1,j)
    u,p,h=solve_ivp(rhs,(0,1),[.1,.4,.7],rtol=1e-12,atol=1e-14,method='DOP853',t_eval=t).y
    e=A*(.7-h)
    q=k(t,e,.5)*(h-p)
    D=np.array([brentq(lambda z:k(x,n0-(n0-v)*np.exp(-f*z),.2)*(g+z)-w,-1e-11,.2,xtol=1e-15) for x,v,g,w in zip(t,e,h-p,q)])
    es=n0-(n0-e)*np.exp(-f*D)
    c=es-e+A*D
    print('LIQ exact mass',j,max(D),min(np.gradient(c,t)),min(1-h-D),max(abs(k(t,es,.2)*(h+D-p)-q)),max(abs((n0-es)*np.exp(f*(h+D-.7))-(n0-e)*np.exp(f*(h-.7)))))
# Mingzhe Yang 2020 CC BY 4.0, https://doi.org/10.17632/bj459ydwsn.3
r=requests.get("https://data.mendeley.com/public-api/datasets/bj459ydwsn/files?folder_id=root&version=3",headers={"Accept":"application/vnd.mendeley-public-dataset.1+json"},timeout=25)
entry=r.json()[0]
url="https://data.mendeley.com/public-files/datasets/bj459ydwsn/files/"+entry['id']+"/file_downloaded?filename=exp_data.xlsx"
print('LIQ public metadata',list(entry['content_details'].keys()))
a=requests.get(url,timeout=40)
if not a.ok:
    print('LIQ unavailable',a.status_code)
    raise SystemExit
assert len(a.content)==entry['size']
book=openpyxl.load_workbook(io.BytesIO(a.content),data_only=True,read_only=True)
for sheet in book:
    rows=list(sheet.values)
    print('LIQ table',sheet.title,len(rows),len(rows[0]),[str(v)[:28] for row in rows[:7] for v in row if isinstance(v,str)][:14])
    x=np.array([[float(v) if isinstance(v,(int,float)) else np.nan for v in row] for row in rows])
    print('LIQ finite',np.isfinite(x).sum(0).tolist()[:16])
    for col in range(min(3,x.shape[1])):
        y=x[:,col]
        y=y[np.isfinite(y)]
        if len(y)>100:print('LIQ steps',col,np.quantile(np.diff(y),[0,.5,1]).tolist())
