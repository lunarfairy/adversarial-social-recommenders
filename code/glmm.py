
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_expit
GH_X, GH_W = np.polynomial.hermite_e.hermegauss(40)   # probabilists' Hermite: weight exp(-x^2/2)
GH_W = GH_W/GH_W.sum()

SPECS = {
  'mckee':   ['deg','xn','xr'],
  'lag':     ['deg','xn','xr','lag','lag_xn','lag_xr'],
  'lag_deg2':['deg','deg2','xn','xr','lag','lag_xn','lag_xr'],
}
def design(P, spec):
    P=P.copy(); P['deg2']=P.deg**2/10; P['lag_xn']=P.lag*P.xn; P['lag_xr']=P.lag*P.xr
    return P[SPECS[spec]].values.astype(float)

def negll(par, y0, pid0, X, y, pid, npl):
    k=X.shape[1]
    g0, lam, logsd, b0 = par[:4]; beta=par[4:4+k]; mu=0.0
    sd=np.exp(logsd)
    u = mu + sd*GH_X                          # nodes (40,)
    eta0 = g0 + lam*u[None,:]                 # round 0: (n0,40)
    ll0 = np.where(y0[:,None]==1, log_expit(eta0), log_expit(-eta0))
    eta = (b0 + X@beta)[:,None] + u[None,:]
    ll = np.where(y[:,None]==1, log_expit(eta), log_expit(-eta))
    L = np.zeros((npl,len(u)))
    np.add.at(L, pid0, ll0); np.add.at(L, pid, ll)
    m = L.max(1, keepdims=True)
    return -(m[:,0] + np.log(np.exp(L-m)@GH_W)).sum()

def fit(P, spec, start=None, hessian=True, drop_forced=True):
    P=P.copy()
    if drop_forced and 'forced' in P: P=P[~P.forced]
    P['pid']=P.group.astype(str)+'_'+P.player.astype(str)
    codes={p:i for i,p in enumerate(P.pid.unique())}; P['pid']=P.pid.map(codes)
    r0=P[P['round']==0]; r=P[(P['round']>0)&P.lag.notna()]
    X=design(r,spec)
    k=X.shape[1]
    x0=np.r_[1.8,0.8,np.log(2.4),0.0,np.zeros(k)] if start is None else start
    args=(r0.coop.values,r0.pid.values,X,r.coop.values,r.pid.values,len(codes))
    res=minimize(negll,x0,args=args,method='L-BFGS-B')
    if not hessian:
        return dict(spec=spec,x=res.x,se=np.full(len(res.x),np.nan),names=['g0','lam','logsd','b0']+SPECS[spec],nll=res.fun,n=len(r)+len(r0),k=len(res.x),conv=res.success)
    # numerical Hessian for SEs
    from scipy.optimize import approx_fprime
    h=1e-4; n=len(res.x); H=np.zeros((n,n))
    for i in range(n):
        e=np.zeros(n); e[i]=h
        H[i]=(approx_fprime(res.x+e,negll,1e-5,*args)-approx_fprime(res.x-e,negll,1e-5,*args))/(2*h)
    H=(H+H.T)/2
    try: se=np.sqrt(np.diag(np.linalg.inv(H)))
    except Exception: se=np.full(n,np.nan)
    names=['g0','lam','logsd','b0']+SPECS[spec]
    return dict(spec=spec,x=res.x,se=se,names=names,nll=res.fun,n=len(r)+len(r0),k=n,conv=res.success)
