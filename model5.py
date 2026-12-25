"""Fifth feature study. The original model, objective and preprocessing are imported unchanged."""
import numpy as np
import torch
from src.features import STATS, CHANNELS, group_features
from src.models import GASCADE
from history import candidates

def features(raw, extra):
    base=np.stack([group_features(np.asfortranarray(v).reshape(-1,10,4)) for v in raw])
    return np.concatenate([base,candidates(raw,base,extra)],axis=-1),STATS+extra

def windows(tokens):
    return np.stack([tokens[:,i:i+8] for i in range(tokens.shape[1]-7)],axis=1).astype('f')
from pathlib import Path
DEVICE='cpu'
from scipy.stats import rankdata
import time
R=Path(__file__).resolve().parent
GROUPS=['G03','G04','G05','G06','G08']
EXTRA=['delta0','rate0','delta30','paa60','iqr60','slope120','mad60','turn60']
NAMES=STATS+EXTRA
PARENT=[0,8,10,8,1,8,1,10]
# Study arms, seeds and horizons are controlled by configs/study.json.
def pool(raw):
    x,names=features(raw,EXTRA[:6])
    mu=x[...,0]
    mad=np.zeros_like(mu);turn=mad.copy()
    for t in range(mu.shape[1]):
        v=mu[:,max(0,t-5):t+1]
        mad[:,t]=np.median(abs(v-np.median(v,1,keepdims=True)),1)
        if t>=2:
            d=np.diff(v,axis=1)
            turn[:,t]=(d[:,1:]*d[:,:-1]<0).mean(1)
    out=np.concatenate([x,mad[...,None],turn[...,None]],-1)
    assert np.isfinite(out).all()
    return out
def rank(x,y,g):
    scores=[];corr=[]
    for ch in range(4):
        z=x[:,:,ch,:].mean(1)
        votes=[]
        for group in np.unique(g):
            sub=g==group
            a=rankdata(np.column_stack((z[sub],y[sub])),axis=0)
            a-=a.mean(0);a/=np.maximum(np.linalg.norm(a,axis=0),1e-12)
            votes.append(a[:,:-1].T@a[:,-1])
        b=x[:,:,ch].reshape(-1,len(NAMES))
        sd=b.std(0)
        b=(b-b.mean(0))/np.maximum(sd,1e-12)
        scores.append(np.where(sd<1e-10,-1.,abs(np.median(votes,axis=0))))
        corr.append(np.clip(abs(b.T@b)/len(b),0.,1.))
    return np.array(scores),np.array(corr)
def choose(code,scores,corr,n_windows,seed=0):
    rng=np.random.default_rng(seed)
    variant=code
    code={'Uniform':'Own44','Random':'Own44','Full':'A'}.get(code,code)
    assert code in ('A','DP','Own44','Own48')
    fixed={'A':[],'DP':[5,9],'R52':[9],'M52':[5],'G52':[4],'RG48':[4,9],
        'MG48':[4,5],'T44':[4,5,9],'Q40':[5,6,7,9],'E40':[2,3,5,9]}
    cols=[];src=[];dst=[];init=[]
    for ch in range(4):
        gas=ch in (0,3)
        def grow(ids,options,k):
            ids=list(ids)
            while len(ids)<k:
                candidates=[j for j in options if j not in ids and scores[ch,j]>=0]
                def merit(j):
                    return scores[ch,j]*np.sqrt(1.-max(corr[ch,j,ids])**2)
                ids.append(max(candidates,key=merit))
            return sorted(ids)
        if code in fixed:
            row=[j for j in range(14) if j not in fixed[code]]
        else:
            base=[0,1,8,10,11,12,13]
            # 12 available local descriptors; remove RMS and median before independent ranking.
            local=[j for j in range(14) if j not in (9,5)]
            n={'Gas40':12 if gas else 8,'Env40':8 if gas else 12,
               'Own44':11,'Own40':10,'Own36':9,'Gas50':12,'Gas52':12,
               'Own48':11,'Swap44':10,'Swap40':9}[code]
            row=grow(base,local,n)
            extra={'Gas50':int(gas),'Gas52':2*int(gas),'Own48':1,'Swap44':1,'Swap40':1}.get(code,0)
            row=grow(row,range(14,len(NAMES)),n+extra)
        if variant=='Uniform': row.append(NAMES.index('rate0'))
        if variant=='Full': row=list(range(22))
        if variant=='Random':
            row=sorted(base+rng.choice([2,3,4,6,7],4,replace=False).tolist()+[int(rng.integers(14,22))])
        # No fabricated measurements: proxies feed ONLY the descriptor path.
        offset=len(dst)
        for j in range(14):
            proxy={2:6,3:7,4:1,5:0,6:2,7:3,9:0}.get(j,0)
            v=j if j in row else proxy if proxy in row else 0
            src.append(offset+row.index(v))
        dst.extend([14*ch+(j if j<14 else PARENT[j-14]) for j in row])
        init.extend([14*ch+j if j<14 else 56 for j in row])
        cols.append(row)
    return dict(code=variant,cols=cols,channels=CHANNELS,columns=[[NAMES[j] for j in a] for a in cols],
                src=src,dst=dst,init=init,width=len(dst),starts=list(range(n_windows)))
def pack(x,m):
    assert m['channels']==CHANNELS and m['columns']==[[NAMES[j] for j in a] for a in m['cols']]
    a=np.concatenate([x[:,:,i][:,:,row] for i,row in enumerate(m['cols'])],-1)
    return windows(a).reshape(-1,8,m['width'])
class MappedDSG(torch.nn.Module):
    def __init__(self,gate,m):
        super().__init__()
        self.gate=gate
        self.register_buffer('src',torch.tensor(m['src'])[None,None])
        self.register_buffer('dst',torch.tensor(m['dst'])[None,None])
    def forward(self,x):
        b,t,_=x.shape
        desc=x.gather(2,self.src.expand(b,t,-1))
        _,w=self.gate(desc)
        w=w.view(b,1,56).gather(2,self.dst.expand(b,1,-1))
        return x*w,w
def build(m,device='cpu'):
    model=GASCADE().to(device)
    if m['code']=='A':return model
    with torch.random.fork_rng(devices=[]),torch.no_grad():
        model.dsg=MappedDSG(model.dsg,m).to(device)
        layer=torch.nn.LSTM(m['width'],128,num_layers=2,batch_first=True,bidirectional=True,dropout=.3)
        state=model.lstm.state_dict()
        for k in ['weight_ih_l0','weight_ih_l0_reverse']:
            state[k]=torch.nn.functional.pad(state[k],(0,1))[:,m['init']]
        layer.load_state_dict(state);model.lstm=layer.to(device)
    return model

