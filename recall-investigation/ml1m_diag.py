import numpy as np, pandas as pd, scipy.sparse as sp, json
rng=np.random.default_rng(0)
df=pd.read_csv('/mnt/user-data/uploads/Graduation Research 2/data/ml-1m/ratings.dat',sep='::',engine='python',names=['u','i','r','t'])
out={}
def ease_B(X,lam):
    G=(X.T@X).toarray().astype(np.float64); G[np.diag_indices_from(G)]+=lam
    P=np.linalg.inv(G); B=P/(-np.diag(P)); B[np.diag_indices_from(B)]=0; return B
def evalrank(S, hist, truth, Ks=(10,20,50)):
    S=S.copy(); S[hist.nonzero()]=-np.inf
    o=np.argsort(-S,1)[:,:max(Ks)]; r={}
    for K in Ks:
        rec=[];prec=[];hr=[];ro=[]
        for a in range(S.shape[0]):
            T=set(truth[a].indices); h=len(T&set(o[a,:K]))
            rec.append(h/min(K,len(T))); ro.append(h/len(T)); prec.append(h/K); hr.append(h>0)
        r[f'@{K}']=dict(recall_min=np.mean(rec),recall_old=np.mean(ro),precision=np.mean(prec),hit_rate=np.mean(hr))
    return r
# --- A) Mult-VAE protocol: binarize r>=4, users>=5, strong generalization, 80/20 fold-in
d=df[df.r>=4]; d=d[d.u.map(d.u.value_counts())>=5]
uids=d.u.unique(); iids=np.sort(d.i.unique()); rng.shuffle(uids)
test_u=set(uids[:750]); trn=d[~d.u.isin(test_u)]; tst=d[d.u.isin(test_u)]
iids=np.sort(trn.i.unique()); tst=tst[tst.i.isin(iids)]
def mat(x,uu=None):
    uu=np.sort(x.u.unique()) if uu is None else uu; return sp.csr_matrix((np.ones(len(x)),(np.searchsorted(uu,x.u),np.searchsorted(iids,x.i))),shape=(len(uu),len(iids))),uu
X,_=mat(trn); B=ease_B(X,300)
fold=[];hold=[]
for u,g in tst.groupby('u'):
    m=rng.random(len(g))<0.8; fold.append(g[m]); hold.append(g[~m])
Xf,uu=mat(pd.concat(fold)); Xh,_=mat(pd.concat(hold).pipe(lambda z:z[z.u.isin(uu)]),uu)
ok=np.asarray(Xh.sum(1)).ravel()>0
out['A_random_userholdout_80_20']={'EASE':evalrank(np.asarray(Xf@B)[ok],Xf[ok],Xh[ok]),
  'Popularity':evalrank(np.tile(np.asarray(X.sum(0)).ravel(),(ok.sum(),1)),Xf[ok],Xh[ok]),
  'mean_heldout_items':float(np.asarray(Xh[ok].sum(1)).mean())}
# --- B) NCF protocol: all ratings implicit, leave-last-one-out, 100 sampled negatives, HR@10
d=df.sort_values(['u','t']); last=d.groupby('u').tail(1); trn=d.drop(last.index)
iids=np.sort(d.i.unique()); uu=np.sort(d.u.unique())
X=sp.csr_matrix((np.ones(len(trn)),(np.searchsorted(uu,trn.u),np.searchsorted(iids,trn.i))),shape=(len(uu),len(iids)))
B=ease_B(X,300); S=np.asarray(X@B); pop=np.asarray(X.sum(0)).ravel()
res={}
for name,SS in (('EASE',S),('Popularity',np.tile(pop,(len(uu),1)))):
    hs=[];nd=[];full=[]
    for a,(u,i) in enumerate(zip(np.searchsorted(uu,last.u),np.searchsorted(iids,last.i))):
        seen=set(X[u].indices); cand=[]
        while len(cand)<100:
            j=rng.integers(len(iids))
            if j not in seen and j!=i and j not in cand: cand.append(j)
        sc=SS[u,[i]+cand]; rank=(sc>sc[0]).sum()
        hs.append(rank<10); nd.append(1/np.log2(rank+2) if rank<10 else 0)
        s2=SS[u].copy(); s2[list(seen)]=-np.inf; full.append((s2>s2[i]).sum()<10)
    res[name]={'HR@10_sampled100':np.mean(hs),'NDCG@10_sampled100':np.mean(nd),'HR@10_full_ranking':np.mean(full)}
out['B_leave_one_out']=res
print(json.dumps(out,indent=1,default=float))
json.dump(out,open('/home/user/diag/ml1m_diag.json','w'),indent=1,default=float)
