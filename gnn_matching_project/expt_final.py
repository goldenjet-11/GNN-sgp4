import numpy as np, pandas as pd, json
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
from xgboost import XGBClassifier
from utils import load_tle, propagate_position, eci_to_radec
from datetime import datetime
import warnings; warnings.filterwarnings('ignore')
torch.manual_seed(42); np.random.seed(42)

all_sats=load_tle('data/active_satellites.tle')
def alt_km(sat):
    try: n=sat['satrec'].nm/60.0; return (398600.4418/max(n**2,1e-15))**(1/3)-6378
    except: return 0
alts=np.array([alt_km(s) for s in all_sats]); leo=np.where((alts>200)&(alts<2000))[0]
n_tgts=3000; tgt_idx=np.random.choice(leo,n_tgts,replace=False); tgt_sats=[all_sats[i] for i in tgt_idx]

def orb_feat(sat):
    try: r=sat['satrec']; return [np.sin(r.inclo),np.cos(r.inclo),np.sin(r.nodeo),np.cos(r.nodeo),np.sin(r.argpo),np.cos(r.argpo)]
    except: return [0]*6
X_orb=np.array([orb_feat(s) for s in tgt_sats])

# Build data
obs_df=pd.read_csv('data/observations_dense.csv'); obs_df=obs_df[obs_df['target_id']<n_tgts]
samples=[]
ts_list=sorted(obs_df['timestep'].unique())[:200]
for ts in ts_list:
    g=obs_df[obs_df['timestep']==ts]; t=pd.to_datetime(g['time_utc'].iloc[0]).to_pydatetime()
    for oid in sorted(g['observer_id'].unique())[:5]:
        r=g[g['observer_id']==oid]
        if len(r)<3: continue
        obs_sat=all_sats[oid]; pos=propagate_position(obs_sat['satrec'],t)
        if pos is None: continue
        ora,odec=eci_to_radec(pos); oi=np.arctan2(pos[2],np.sqrt(pos[0]**2+pos[1]**2))
        from sgp4.api import jday
        jd,fr=jday(t.year,t.month,t.day,t.hour,t.minute,t.second)
        e,rv,vv=obs_sat['satrec'].sgp4(jd,fr)
        if e!=0: continue
        vx,vy,vz=vv; rec=obs_sat['satrec'];
        obs_a=(398600.4418/(rec.nm/60.0)**2)**(1/3)/10000; th=t.hour+t.minute/60
        feat=[ora/360,(odec+90)/180,np.sin(np.radians(ora)),np.cos(np.radians(ora)),
              np.sin(np.radians(odec)),np.cos(np.radians(odec)),np.sin(oi),np.cos(oi),
              vx/10,vy/10,vz/10,obs_a,rec.ecco,
              np.sin(rec.inclo),np.cos(rec.inclo),np.sin(rec.nodeo),np.cos(rec.nodeo),
              np.sin(2*np.pi*th/24),np.cos(2*np.pi*th/24)]
        samples.append((ts,oid,feat,set(int(x) for x in r['target_id'].unique())))

print(f'Total samples: {len(samples)}')

results=[]

for n_bkts in [50, 75, 100]:
    buckets=KMeans(n_clusters=n_bkts,random_state=42,n_init=10).fit_predict(X_orb)
    sizes=np.bincount(buckets)
    centroids_t=torch.tensor(KMeans(n_clusters=n_bkts,random_state=42,n_init=10).fit(X_orb).cluster_centers_,dtype=torch.float32)
    nbrs=NearestNeighbors(n_neighbors=6,metric='cosine'); nbrs.fit(centroids_t.numpy())
    bkt_edges=[[b,nbb] for b in range(n_bkts) for nbb in nbrs.kneighbors([centroids_t.numpy()[b]],return_distance=False)[0] if nbb!=b]
    bkt_edges_t=torch.tensor(bkt_edges,dtype=torch.long)
    src=bkt_edges_t[:,0]; dst=bkt_edges_t[:,1]
    deg_cached=torch.bincount(dst,minlength=n_bkts).float().clamp(min=1)

    # Split by TIMESTEP
    n_ts=len(ts_list); train_ts=set(ts_list[:int(n_ts*.7)]); test_ts=set(ts_list[int(n_ts*.7):])
    X_tr=[]; y_tr=[]; X_te=[]; y_te=[]
    y_te_ref=[]; y_tr_ref=[]
    for ts,oid,feat,ref in samples:
        vb=set(buckets[tid] for tid in ref if tid<n_tgts)
        lb=np.zeros(n_bkts,dtype=np.float32)
        for b in vb: lb[b]=1
        if ts in train_ts: X_tr.append(feat); y_tr.append(lb); y_tr_ref.append(ref)
        else: X_te.append(feat); y_te.append(lb); y_te_ref.append(ref)

    X_tr=np.array(X_tr,dtype=np.float32); y_tr=np.array(y_tr,dtype=np.float32)
    X_te=np.array(X_te,dtype=np.float32); y_te=np.array(y_te,dtype=np.float32)

    # === GNN-Graph ===
    obs_dim=X_tr.shape[1]; hidden=128
    obs_enc=nn.Sequential(nn.Linear(obs_dim,hidden),nn.ReLU(),nn.Linear(hidden,hidden))
    bkt_enc=nn.Sequential(nn.Linear(6,hidden),nn.ReLU(),nn.Linear(hidden,hidden))
    layers=[]
    for _ in range(3):
        layers.append((nn.Linear(hidden*2,hidden),nn.Linear(hidden*2,hidden),nn.LayerNorm(hidden)))
    scorer=nn.Sequential(nn.Linear(hidden,hidden),nn.ReLU(),nn.Dropout(0.2),nn.Linear(hidden,1))
    params=list(obs_enc.parameters())+list(bkt_enc.parameters())+list(scorer.parameters())
    for o2b,b2b,n in layers: params+=list(o2b.parameters())+list(b2b.parameters())+list(n.parameters())
    opt=torch.optim.Adam(params,lr=1e-3,weight_decay=1e-5)
    X_tr_t=torch.tensor(X_tr); y_tr_t=torch.tensor(y_tr)

    for ep in range(100):
        B=X_tr_t.shape[0]; o=obs_enc(X_tr_t); b=bkt_enc(centroids_t).unsqueeze(0).expand(B,-1,-1)
        for o2b,b2b,n in layers:
            b=F.relu(o2b(torch.cat([b,o.unsqueeze(1).expand(-1,n_bkts,-1)],-1)))
            msg=b[:,src]; agg=torch.zeros(B,n_bkts,b.shape[-1])
            agg.scatter_add_(1,dst.unsqueeze(0).unsqueeze(-1).expand(B,-1,b.shape[-1]),msg)
            agg=agg/deg_cached.unsqueeze(0).unsqueeze(-1)
            b=n(b+F.relu(b2b(torch.cat([b,agg],-1))))
        scores=scorer(b).squeeze(-1)
        loss=F.binary_cross_entropy_with_logits(scores,y_tr_t,pos_weight=torch.tensor(5.0))
        opt.zero_grad(); loss.backward(); opt.step()

    # Test GNN
    with torch.no_grad():
        X_te_t=torch.tensor(X_te)
        B=X_te_t.shape[0]; o=obs_enc(X_te_t); b=bkt_enc(centroids_t).unsqueeze(0).expand(B,-1,-1)
        for o2b,b2b,n in layers:
            b=F.relu(o2b(torch.cat([b,o.unsqueeze(1).expand(-1,n_bkts,-1)],-1)))
            msg=b[:,src]; agg=torch.zeros(B,n_bkts,b.shape[-1])
            agg.scatter_add_(1,dst.unsqueeze(0).unsqueeze(-1).expand(B,-1,b.shape[-1]),msg)
            agg=agg/deg_cached.unsqueeze(0).unsqueeze(-1)
            b=n(b+F.relu(b2b(torch.cat([b,agg],-1))))
        s_gnn=scorer(b).squeeze(-1).numpy()

    # === XGBoost (comparison) ===
    y_prob=np.zeros((len(y_te),n_bkts))
    for b in range(n_bkts):
        if y_tr[:,b].sum()==0: continue
        r=(len(y_tr)-y_tr[:,b].sum())/max(y_tr[:,b].sum(),1)
        m=XGBClassifier(n_estimators=80,max_depth=6,scale_pos_weight=min(r,20),verbosity=0,n_jobs=-1,random_state=42)
        m.fit(X_tr,y_tr[:,b]); y_prob[:,b]=m.predict_proba(X_te)[:,1]
    s_xgb=y_prob

    # Evaluate both
    for model_name,s_pred in [('GNN-Graph',s_gnn),('XGBoost',s_xgb)]:
        for K in [5,7,10,12,15,20,25,30]:
            n_hit,n_vis,total,n_sgp4=0,0,0,0
            for i in range(len(y_te)):
                tk=set(np.argsort(s_pred[i])[-K:]); tr=set(np.where(y_te[i]==1)[0])
                if len(tr)>0: n_hit+=1 if len(tr&tk)>0 else 0; n_vis+=1
                n_sgp4+=sum(sizes[b] for b in tk); total+=1
            cr=n_hit/max(n_vis,1); ss=(n_tgts*total-n_sgp4)/(n_tgts*total)
            results.append({'model':model_name,'buckets':n_bkts,'K':K,'recall':cr,'sgp4_saved':ss})

# Print summary
results.sort(key=lambda r:r['recall']*r['sgp4_saved'],reverse=True)
print(f'\n=== FINAL RESULTS (Time-based split) ===')
print(f'{"Model":<12} {"Bkts":<6} {"K":<5} {"Recall":<10} {"Saved":<8}')
for r in results:
    if r['sgp4_saved']>0.3:
        print(f'{r["model"]:<12} {r["buckets"]:<6} {r["K"]:<5} {r["recall"]:.4f}     {r["sgp4_saved"]*100:.0f}%')

# Best per model
for m in ['GNN-Graph','XGBoost']:
    best=max([r for r in results if r['model']==m],key=lambda r:r['recall']*r['sgp4_saved'])
    print(f'\n{m} BEST: Bkts={best["buckets"]}, K={best["K"]}, Recall={best["recall"]:.3f}, Saved={best["sgp4_saved"]*100:.0f}%')
    # Best at >=60% saved
    best60=max([r for r in results if r['model']==m and r['sgp4_saved']>=0.6],key=lambda r:r['recall'],default=None)
    if best60: print(f'{m} @60% saved: Recall={best60["recall"]:.3f}, Bkts={best60["buckets"]}, K={best60["K"]}')
