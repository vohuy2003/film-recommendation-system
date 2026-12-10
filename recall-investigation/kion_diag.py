import numpy as np, pandas as pd, scipy.sparse as sp, json, time, sys
K=10
ev=pd.read_pickle('/home/user/diag/films.pkl')
tr=ev[ev.last_watch_dt<'2021-08-05']; va=ev[(ev.last_watch_dt>='2021-08-05')&(ev.last_watch_dt<'2021-08-15')]; te=ev[ev.last_watch_dt>='2021-08-15']
out={}
# ---- reproduce cohort (lightgcn_data.prepare_split)
ucnt=tr.groupby('user_id').size(); items0=np.sort(tr.item_id.unique())
elig=ucnt.index[ucnt>=3]
def cohort(fut):
    known=fut[fut.item_id.isin(items0)&fut.user_id.isin(elig)]
    users=np.sort(known.user_id.unique())
    n_elig=len(users)
    users=np.sort(np.random.default_rng(42).choice(users,3000,replace=False))
    return users, known[known.user_id.isin(users)], n_elig
users,tk,n_elig=cohort(te)
vusers,vk,_=cohort(va)
# ---- funnel
te_users=te.user_id.unique()
out['funnel']={'test_interactions':len(te),'test_users':len(te_users),
 'test_inter_cold_item':float((~te.item_id.isin(items0)).mean()),
 'test_users_no_train':float((~pd.Series(te_users).isin(ucnt.index)).mean()),
 'test_users_1_2_train':float(pd.Series(te_users).map(ucnt).between(1,2).mean()),
 'eligible_3plus_warm_users':int(n_elig)}
R=tk.groupby('user_id').item_id.apply(set); Rd=tk[tk.watched_pct>=50].groupby('user_id').item_id.apply(set)
sz=R.map(len)
out['cohort']={'users':len(users),'mean_R':float(sz.mean()),'median_R':float(sz.median()),'share_R_eq1':float((sz==1).mean()),'share_R_le2':float((sz<=2).mean()),'share_R_gt10':float((sz>10).mean()),
 'train_hist_median':float(ucnt.reindex(users).median()),'train_hist_mean':float(ucnt.reindex(users).mean())}
# oracle bound for OLD recall@10: min(10,|R|)/|R|
out['cohort']['upper_bound_old_recall10']=float((np.minimum(10,sz)/sz).mean())
print(json.dumps(out,indent=1)); sys.stdout.flush()

def build(train_df):
    it=np.sort(train_df.item_id.unique()); uid=np.sort(train_df.user_id.unique())
    r=np.searchsorted(uid,train_df.user_id.values); c=np.searchsorted(it,train_df.item_id.values)
    X=sp.csr_matrix((np.ones(len(r),np.float32),(r,c)),shape=(len(uid),len(it)))
    return X,uid,it
def metrics(recs, Rmap, label):
    res={}
    for Kc in (10,20,50,100):
        ro=[];rn=[];pr=[];hr=[];nd=[]
        for u,rec in recs.items():
            if u not in Rmap.index: continue
            P=Rmap[u]; h=np.array([x in P for x in rec[:Kc]],float)
            ro.append(h.sum()/len(P)); rn.append(h.sum()/min(Kc,len(P))); pr.append(h.sum()/Kc); hr.append(h.max())
            disc=1/np.log2(np.arange(2,Kc+2)); nd.append((h*disc).sum()/disc[:min(Kc,len(P))].sum())
        res[f'@{Kc}']={'recall_old':np.mean(ro),'recall_min':np.mean(rn),'precision':np.mean(pr),'hit_rate':np.mean(hr),'ndcg':np.mean(nd),'users':len(ro)}
    return res
def topk(S, X_hist_rows, it, Kmax=100):
    S=S.copy(); S[X_hist_rows.nonzero()]=-np.inf
    idx=np.argpartition(-S,Kmax,axis=1)[:,:Kmax]
    o=np.take_along_axis(S,idx,1).argsort(1)[:,::-1]
    return it[np.take_along_axis(idx,o,1)]
def run(train_df, users, score_fn, name, Rsets):
    X,uid,it=build(train_df)
    rows=np.searchsorted(uid,users); assert (uid[rows]==users).all()
    S=score_fn(X,uid,it,rows)
    top=topk(S,X[rows],it)
    recs={u:top[i] for i,u in enumerate(users)}
    r={k:metrics(recs,v,k) for k,v in Rsets.items()}
    out.setdefault('methods',{})[name]=r
    print(name, {k:{m:round(x,4) for m,x in r[k]['@10'].items()} for k in r}); sys.stdout.flush()
    return recs
def pop_fn(window_df=None):
    def f(X,uid,it,rows):
        if window_df is None: p=np.asarray(X.sum(0)).ravel()
        else: p=window_df.groupby('item_id').size().reindex(it,fill_value=0).values.astype(float)
        return np.tile(p,(len(rows),1)).astype(np.float64)
    return f
def ease_fn(lam):
    def f(X,uid,it,rows):
        t=time.time(); G=(X.T@X).toarray().astype(np.float64); G[np.diag_indices_from(G)]+=lam
        P=np.linalg.inv(G); B=P/(-np.diag(P)); B[np.diag_indices_from(B)]=0
        S=(X[rows]@B); print(' ease fit',round(time.time()-t),'s'); return np.asarray(S)
    return f
Rsets={'watch':R,'deep':Rd}
which=sys.argv[1:] or ['pop','ease','tv']
if 'pop' in which:
    run(tr,users,pop_fn(),'popularity_all_train',Rsets)
    for d in (7,14,30):
        w=tr[tr.last_watch_dt>=pd.Timestamp('2021-08-05')-pd.Timedelta(days=d)]
        run(tr,users,pop_fn(w),f'popularity_last{d}d_train',Rsets)
    trva=pd.concat([tr,va]); w=va
    run(trva,users,pop_fn(w),'popularity_val_week(train+val)',Rsets)
if 'ease' in which:
    # tune lambda on validation cohort
    best=None
    for lam in (100,500,2000):
        vR=vk.groupby('user_id').item_id.apply(set)
        X,uid,it=build(tr); rows=np.searchsorted(uid,vusers)
        S=ease_fn(lam)(X,uid,it,rows); top=topk(S,X[rows],it)
        m=metrics({u:top[i] for i,u in enumerate(vusers)},vR,'v')['@10']['ndcg']
        print('val lam',lam,m); out.setdefault('ease_val',{})[lam]=m
        if best is None or m>best[1]: best=(lam,m)
    lam=best[0]; out['ease_lambda']=lam
    run(tr,users,ease_fn(lam),'EASE_train_only',Rsets)
if 'tv' in which:
    lam=out.get('ease_lambda',500)
    trva=pd.concat([tr,va])
    run(trva,users,ease_fn(lam),'EASE_train+val',Rsets)
    # recency-boost: EASE scores * blend with val-week popularity
    def blend(X,uid,it,rows):
        S=ease_fn(lam)(X,uid,it,rows)
        p=va.groupby('item_id').size().reindex(it,fill_value=0).values.astype(float)
        p=np.log1p(p)/np.log1p(p).max()
        Sn=S/ (np.abs(S).max(1,keepdims=True)+1e-9)
        best=None
        return Sn+0.3*p
    run(trva,users,blend,'EASE_train+val+recentpop0.3',Rsets)
json.dump(out,open(f'/home/user/diag/kion_diag_{"_".join(which)}.json','w'),indent=1,default=float)
