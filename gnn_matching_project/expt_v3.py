import numpy as np, pandas as pd, json
from sklearn.cluster import KMeans, AgglomerativeClustering, SpectralClustering
from sklearn.ensemble import VotingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from utils import load_tle, propagate_position, eci_to_radec
from datetime import datetime, timedelta
import warnings; warnings.filterwarnings('ignore')
np.random.seed(42)

all_sats=load_tle('data/active_satellites.tle')
norad_to_sat={s['norad_id']:s for s in all_sats}
obs_sats={}
for _,r in pd.read_csv('data/observers_stk.csv').iterrows():
    s=norad_to_sat.get(r['norad_id'])
    if s is not None: obs_sats[r['observer_id']]=s
tgt_csv=pd.read_csv('data/targets_stk.csv'); n_tgts=len(tgt_csv)
tgt_sats=[norad_to_sat.get(r['norad_id']) for _,r in tgt_csv.iterrows()]
def orb_feat(sat):
    try: r=sat['satrec']; return [np.sin(r.inclo),np.cos(r.inclo),np.sin(r.nodeo),np.cos(r.nodeo),np.sin(r.argpo),np.cos(r.argpo)]
    except: return [0]*6
X_orb=np.array([orb_feat(s) if s else [0]*6 for s in tgt_sats])

# Load data
obs_df=pd.read_csv('data/observations_stk.csv')
ts_all=sorted(obs_df['timestep'].unique())[:120]
obs_sample=obs_df[obs_df['timestep'].isin(ts_all)]
sample_rows=[]
for ts in sorted(obs_sample['timestep'].unique()):
    g=obs_sample[obs_sample['timestep']==ts]
    oids=sorted(g['observer_id'].unique())
    if len(oids)>50: oids=np.random.choice(oids,50,replace=False)
    sample_rows.append(g[g['observer_id'].isin(oids)])
obs_sample=pd.concat(sample_rows)

# Build samples with richer features
def get_obs_features(obs_sat, t_utc):
    pos=propagate_position(obs_sat['satrec'],t_utc)
    if pos is None: return None
    ora,odec=eci_to_radec(pos)
    from sgp4.api import jday; jd,fr=jday(t_utc.year,t_utc.month,t_utc.day,t_utc.hour,t_utc.minute,t_utc.second)
    e,rv,vv=obs_sat['satrec'].sgp4(jd,fr)
    if e!=0: return None
    rec=obs_sat['satrec']
    vx,vy,vz=vv
    obs_a=(398600.4418/(rec.nm/60.0)**2)**(1/3)/10000
    oi=np.arctan2(pos[2],np.sqrt(pos[0]**2+pos[1]**2))
    return [ora/360,(odec+90)/180,np.sin(np.radians(ora)),np.cos(np.radians(ora)),
            np.sin(np.radians(odec)),np.cos(np.radians(odec)),np.sin(oi),np.cos(oi),
            vx/10,vy/10,vz/10,obs_a,rec.ecco,
            np.sin(rec.inclo),np.cos(rec.inclo),np.sin(rec.nodeo),np.cos(rec.nodeo),
            np.sin(rec.argpo),np.cos(rec.argpo),np.sin(rec.mo),np.cos(rec.mo)]

samples=[]
for ts in sorted(obs_sample['timestep'].unique()):
    g=obs_sample[obs_sample['timestep']==ts]; t=pd.to_datetime(g['time_utc'].iloc[0]).to_pydatetime()
    for oid in sorted(g['observer_id'].unique()):
        r=g[g['observer_id']==oid]
        obs_sat=obs_sats.get(oid)
        if obs_sat is None: continue
        feat=get_obs_features(obs_sat,t)
        if feat is None: continue
        # Add temporal context
        th=t.hour+t.minute/60
        feat.extend([np.sin(2*np.pi*th/24),np.cos(2*np.pi*th/24)])
        samples.append((ts,oid,feat,set(int(x) for x in r['target_id'].unique())))

print(f'{len(samples)} samples, {len(samples[0][2])} features')

train_ts=set(ts_all[:int(len(ts_all)*.7)])
test_ts=set(ts_all[int(len(ts_all)*.7):])

results=[]
for n_bkts in [250, 350]:
    for cluster_name, cluster_algo in [
        ('KMeans', KMeans(n_clusters=n_bkts,random_state=42,n_init=10)),
        ('Agglomerative', AgglomerativeClustering(n_clusters=n_bkts)),
    ]:
        buckets=cluster_algo.fit_predict(X_orb)
        sizes=np.bincount(buckets)

        X_tr,y_tr,X_te,y_te,y_te_ref=[],[],[],[],[]
        for ts,oid,feat,ref in samples:
            vb=set(buckets[tid] for tid in ref if tid<n_tgts); lb=np.zeros(n_bkts,dtype=np.float32)
            for b in vb: lb[b]=1
            if ts in train_ts: X_tr.append(feat); y_tr.append(lb)
            else: X_te.append(feat); y_te.append(lb); y_te_ref.append(ref)
        X_tr=np.array(X_tr); y_tr=np.array(y_tr); X_te=np.array(X_te); y_te=np.array(y_te)

        # XGBoost (primary)
        y_prob_xgb=np.zeros((len(y_te),n_bkts))
        for b in range(n_bkts):
            if y_tr[:,b].sum()==0: continue
            r=(len(y_tr)-y_tr[:,b].sum())/max(y_tr[:,b].sum(),1)
            m=XGBClassifier(n_estimators=150,max_depth=8,learning_rate=0.05,
                           scale_pos_weight=min(r,30),verbosity=0,n_jobs=-1,random_state=42,
                           subsample=0.8,colsample_bytree=0.8)
            m.fit(X_tr,y_tr[:,b]); y_prob_xgb[:,b]=m.predict_proba(X_te)[:,1]

        # LightGBM
        y_prob_lgb=np.zeros((len(y_te),n_bkts))
        for b in range(n_bkts):
            if y_tr[:,b].sum()==0: continue
            r=(len(y_tr)-y_tr[:,b].sum())/max(y_tr[:,b].sum(),1)
            m=LGBMClassifier(n_estimators=150,max_depth=8,learning_rate=0.05,
                            scale_pos_weight=min(r,30),verbose=-1,n_jobs=-1,random_state=42,
                            subsample=0.8,colsample_bytree=0.8)
            m.fit(X_tr,y_tr[:,b]); y_prob_lgb[:,b]=m.predict_proba(X_te)[:,1]

        # Ensemble: average probabilities
        y_prob=(y_prob_xgb+y_prob_lgb)/2

        for model_name,y_p in [('XGB',y_prob_xgb),('LGB',y_prob_lgb),('Ensemble',y_prob)]:
            for K in [3,5,8,10,15]:
                n_hit,total,n_sgp4=0,0,0
                for i in range(len(y_te)):
                    tk=set(np.argsort(y_p[i])[-K:]); tr=set(np.where(y_te[i]==1)[0])
                    if len(tr)>0: n_hit+=1 if len(tr&tk)>0 else 0; total+=1
                    n_sgp4+=sum(sizes[b] for b in tk)
                cr=n_hit/max(total,1); ss=(n_tgts*total-n_sgp4)/(n_tgts*total)
                results.append((model_name,cluster_name,n_bkts,K,cr,ss,n_tgts*(1-ss)/K))

# Print best
results.sort(key=lambda r:r[4]*r[5],reverse=True)
print(f'\n=== BEST ===')
seen=set()
for r in results:
    key=(r[2],r[3])
    if key not in seen and r[5]>0.85:
        seen.add(key)
        print(f'{r[0]:<10} {r[1]:<15} Bkts={r[2]:<4} K={r[3]:<3}: Recall={r[4]:.3f}, Saved={r[5]*100:.0f}%, Tgts={r[6]:.0f}')
json.dump(results,open('data/v3_results.json','w'))
print(f'\nSaved {len(results)} results')
