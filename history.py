"""Only completed 10-minute blocks of the same recording are visible."""
import numpy as np
# Equal 3+3 block means are exactly two-segment PAA for six blocks.

def candidates(raw,base,extra):
    mu=base[...,0]
    n,k,_=mu.shape
    delta=mu-mu[:,0:1]
    age=np.maximum(1,np.arange(k)*10)[None,:,None]
    lag=mu-mu[:,np.maximum(0,np.arange(k)-3)]
    trend=np.zeros_like(mu)
    iqr=np.empty_like(mu)
    for j in range(k):
        vals=mu[:,max(0,j-11):j+1]
        t=np.arange(vals.shape[1])*10.
        t-=t.mean()
        trend[:,j]=np.einsum("ntc,t->nc",vals,t)/max(1.,t@t)
        block=raw[:,max(0,(j-5)*10):(j+1)*10]
        l,u=np.quantile(block,[.25,.75],axis=1)
        iqr[:,j]=u-l
    # For the first 50 min use the two longest equal adjacent halves, no padding.
    paa=np.zeros_like(mu)
    for j in range(1,5):
        size=(j+1)//2
        paa[:,j]=mu[:,j+1-size:j+1].mean(1)-mu[:,j+1-2*size:j+1-size].mean(1)
    if "paa60" in extra:
        past=np.lib.stride_tricks.sliding_window_view(mu,6,axis=1).reshape(-1,4,6)
        paa[:,5:]=(past[:,:,3:].mean(2)-past[:,:,:3].mean(2)).reshape(n,k-5,4)
    pool=dict(delta0=delta,rate0=delta/age,delta30=lag,paa60=paa,iqr60=iqr,slope120=trend)
    return np.stack([pool[s] for s in extra],axis=-1)
