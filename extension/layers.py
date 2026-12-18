import numpy as np
from scipy.special import erf,expit
def fit(train,linear,seed=1703):
    x,m,s,y=train
    loc=x.mean(0); scale=x.std(0).clip(.05)
    X=((x-loc)/scale).clip(-4,4)
    Y=(y-m)/s
    rng=np.random.default_rng(seed)
    n=len(loc)
    W=rng.normal(0,n**-.5,(n,16))
    c=np.zeros(16)
    V=np.zeros((n if linear else 16,2));b2=np.zeros(2)
    params=[V,b2,W,c]
    first=[np.zeros_like(w) for w in params];second=[v.copy() for v in first]
    for step in range(1,101):
        ids=rng.integers(0,len(X),512)
        xi=X[ids]
        z=xi@W+c
        h=xi if linear else z*expit(z)
        u=np.tanh(h@V+b2)
        a,b=.5*u.T
        sd=np.exp(b)
        r=(Y[ids]-a)/sd
        # Exact derivatives of Gaussian CRPS plus 0.1 times squared departure.
        da=-erf(r/np.sqrt(2))+.20*a
        db=sd*(.7978845608*np.exp(-.5*r*r)-.5641895835)+.20*b
        g=np.column_stack([da,db])*.5*(1-u*u)/len(ids)
        grads=[h.T@g,g.sum(0)]
        if not linear:
            dh=(g@V.T)*expit(z)*(1+z*expit(-z))
            grads.extend([xi.T@dh,dh.sum(0)])
        for j,dj in enumerate(grads):
            first[j]=.9*first[j]+.1*dj
            second[j]=.999*second[j]+.001*dj*dj
            params[j]*=1-.009*.02
            params[j]-=.009*(first[j]/(1-.9**step))/(np.sqrt(second[j]/(1-.999**step))+1e-8)
    def transform(x):
        xi=((x-loc)/scale).clip(-4,4)
        z=xi@W+c
        h=xi if linear else z*expit(z)
        a,b=.5*np.tanh(h@V+b2).T
        return a,np.exp(b)
    # Restore global 90% coverage on the fitting blocks only.
    a,b=transform(x)
    k=np.quantile(np.abs((y-m)/s-a)/b,.9)/1.645
    return transform,k,dict(loc=loc,scale=scale,k=k,W=W,c=c,V=V,b2=b2)
