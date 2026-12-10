import numpy as np, pandas as pd, scipy.sparse as sp, json
rng=np.random.default_rng(0)
ev=pd.read_pickle('/home/user/diag/films.pkl')
tr=ev[ev.last_watch_dt<'2021-08-05']; te=ev[ev.last_watch_dt>='2021-08-15']
ucnt=tr.groupby('user_id').size(); it=np.sort(tr.item_id.unique()); elig=ucnt.index[ucnt>=3]
known=te[te.item_id.isin(it)&te.user_id.isin(elig)]
users=np.sort(np.random.default_rng(42).choice(np.sort(known.user_id.unique()),3000,replace=False))
R=known[known.user_id.isin(users)].groupby('user_id').item_id.apply(list)
uid=np.sort(tr.user_id.unique())
X=sp.csr_matrix((np.ones(len(tr),np.float32),(np.searchsorted(uid,tr.user_id),np.searchsorted(it,tr.item_id))),shape=(len(uid),len(it)))
G=(X.T@X).toarray().astype(np.float64); G[np.diag_indices_from(G)]+=2000
P=np.linalg.inv(G); B=P/(-np.diag(P)); B[np.diag_indices_from(B)]=0
rows=np.searchsorted(uid,users); S=np.asarray(X[rows]@B); pop=np.asarray(X.sum(0)).ravel()
out={}
for name,SS in (('EASE_train_only',S),('Popularity',np.tile(pop,(len(users),1)))):
    hs=[];full=[]
    for a,u in enumerate(users):
        seen=set(X[rows[a]].indices); pos=set(np.searchsorted(it,R[u])); i=np.searchsorted(it,rng.choice(R[u]))
        cand=set()
        while len(cand)<100:
            j=int(rng.integers(len(it)))
            if j not in seen and j not in pos: cand.add(j)
        sc=SS[a,[i]+list(cand)]; hs.append((sc>sc[0]).sum()<10)
        s2=SS[a].copy(); s2[list(seen)]=-np.inf; s2[list(pos-{i})]=-np.inf; full.append((s2>s2[i]).sum()<10)
    out[name]={'HR@10_sampled100':float(np.mean(hs)),'HR@10_full_one_target':float(np.mean(full))}
print(out); json.dump(out,open('/home/user/diag/kion_sampled.json','w'),indent=1)
