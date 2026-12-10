"""Mult-VAE on Kion: train-only vs train+val (recall investigation). Run: python recall-investigation/kion_multvae_trainval.py"""
import numpy as np, pandas as pd, scipy.sparse as sp, torch, json, sys, time
from torch import nn; import torch.nn.functional as F
torch.manual_seed(42); np.random.seed(42); from pathlib import Path; import zipfile
DEV=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); print('device',DEV,flush=True)
ROOT=Path(__file__).resolve().parents[1]; OUT=Path(__file__).resolve().parent/'results'; OUT.mkdir(exist_ok=True)
with zipfile.ZipFile(ROOT/'data'/'kion-learning'/'data_en.zip') as z:
    ev=pd.read_csv(z.open('data_en/interactions.csv'),usecols=['user_id','item_id','last_watch_dt','watched_pct'],parse_dates=['last_watch_dt'])
    its=pd.read_csv(z.open('data_en/items_en.csv'),usecols=['item_id','content_type'])
ev=ev[ev.item_id.isin(its.loc[its.content_type=='film','item_id'])]
tr=ev[ev.last_watch_dt<'2021-08-05']; va=ev[(ev.last_watch_dt>='2021-08-05')&(ev.last_watch_dt<'2021-08-15')]; te=ev[ev.last_watch_dt>='2021-08-15']
ucnt=tr.groupby('user_id').size(); items0=np.sort(tr.item_id.unique()); elig=ucnt.index[ucnt>=3]
known=te[te.item_id.isin(items0)&te.user_id.isin(elig)]
users=np.sort(np.random.default_rng(42).choice(np.sort(known.user_id.unique()),3000,replace=False))
R=known[known.user_id.isin(users)].groupby('user_id').item_id.apply(set)
def run(train_df,hidden,latent,epochs,tag):
    it=np.sort(train_df.item_id.unique()); uid=np.sort(train_df.user_id.unique())
    X=sp.csr_matrix((np.ones(len(train_df),np.float32),(np.searchsorted(uid,train_df.user_id),np.searchsorted(it,train_df.item_id))),shape=(len(uid),len(it)))
    n=len(it)
    enc=nn.Sequential(nn.Linear(n,hidden),nn.Tanh(),nn.Linear(hidden,2*latent)).to(DEV); dec=nn.Sequential(nn.Linear(latent,hidden),nn.Tanh(),nn.Linear(hidden,n)).to(DEV)
    opt=torch.optim.Adam(list(enc.parameters())+list(dec.parameters()),lr=1e-3); drop=nn.Dropout(0.5)
    rows=np.searchsorted(uid,users); res={}
    step=0
    for ep in range(1,epochs+1):
        enc.train();dec.train(); perm=np.random.permutation(X.shape[0]); t=time.time()
        for s in range(0,len(perm),512):
            xb=torch.from_numpy(X[perm[s:s+512]].toarray()).to(DEV)
            mu,lv=enc(drop(F.normalize(xb))).chunk(2,1); z=mu+torch.randn_like(mu)*torch.exp(.5*lv)
            beta=min(0.2,step/20000); step+=1
            loss=-(F.log_softmax(dec(z),1)*xb).sum(1).mean()+beta*(0.5*(lv.exp()+mu**2-1-lv)).sum(1).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        enc.eval();dec.eval()
        with torch.no_grad():
            xb=torch.from_numpy(X[rows].toarray()).to(DEV); S=dec(enc(F.normalize(xb)).chunk(2,1)[0]).cpu().numpy()
        S[X[rows].nonzero()]=-np.inf; top=it[np.argsort(-S,1)[:,:10]]
        ro=[];rn=[];hr=[]
        for a,u in enumerate(users):
            P=R[u]; h=sum(x in P for x in top[a]); ro.append(h/len(P)); rn.append(h/min(10,len(P))); hr.append(h>0)
        res[ep]=dict(recall_old=np.mean(ro),recall_min=np.mean(rn),hit_rate=np.mean(hr))
        print(tag,ep,{k:round(v,4) for k,v in res[ep].items()},round(time.time()-t),'s',flush=True)
    return res
out={}
out['multvae_train_only_h200']=run(tr,200,64,10,'train_only_h200')
out['multvae_train+val_h200']=run(pd.concat([tr,va]),200,64,10,'train+val_h200')
out['multvae_train+val_h600_l200']=run(pd.concat([tr,va]),600,200,10,'train+val_h600')
out['note']='Diagnostic: test metrics printed each epoch (no epoch selection); cohort = same 3000 test users seed 42.'
json.dump(out,open(OUT/'kion_multvae_trainval.json','w'),indent=1,default=float)
