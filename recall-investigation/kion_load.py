import numpy as np, pandas as pd, pickle, os
D='/home/user/dl/data_en'
ev=pd.read_csv(f'{D}/interactions.csv',usecols=['user_id','item_id','last_watch_dt','total_dur','watched_pct'],parse_dates=['last_watch_dt'])
it=pd.read_csv(f'{D}/items_en.csv',usecols=['item_id','content_type','release_year'])
films=it.loc[it.content_type=='film','item_id'].unique()
ev=ev[ev.item_id.isin(films)].copy()
ev['watched_pct']=ev.watched_pct.fillna(0)
ev.to_pickle('/home/user/diag/films.pkl')
print(len(ev), ev.last_watch_dt.min(), ev.last_watch_dt.max())
