import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
from utils import load_tle, propagate_position, eci_to_radec
from datetime import datetime, timedelta
import warnings; warnings.filterwarnings('ignore')
torch.manual_seed(42); np.random.seed(42)

all_sats=load_tle('data/active_satellites.tle'); norad={s['norad_id']:s for s in all_sats}
obs_sats={}
for _,r in pd.read_csv('data/observers_stk.csv').iterrows():
    s=norad.get(r['norad_id'])
    if s is not None: obs_sats[r['observer_id']]=s
tgt_csv=pd.read_csv('data/targets_stk.csv'); n_tgts=len(tgt_csv)
tgt_sats=[norad.get(r['norad_id']) for _,r in tgt_csv.iterrows()]
def orb_feat(sat):
    try: r=sat['satrec']; return [np.sin(r.inclo),np.cos(r.inclo),np.sin(r.nodeo),np.cos(r.nodeo),np.sin(r.argpo),np.cos(r.argpo)]
    except: return [0]*6
X_orb=np.array([orb_feat(s) if s else [0]*6 for s in tgt_sats])

n_bkts=300
kmeans=KMeans(n_clusters=n_bkts,random_state=42,n_init=10); buckets=kmeans.fit_predict(X_orb)
centroids_t=torch.tensor(kmeans.cluster_centers_.astype(np.float32))
sizes=np.bincount(buckets)
nbrs=NearestNeighbors(n_neighbors=6,metric='cosine'); nbrs.fit(centroids_t.numpy())
bkt_edges=[[b,nbb] for b in range(n_bkts) for nbb in nbrs.kneighbors([centroids_t.numpy()[b]],return_distance=False)[0] if nbb!=b]
bkt_edges_t=torch.tensor(bkt_edges,dtype=torch.long)
src=bkt_edges_t[:,0]; dst=bkt_edges_t[:,1]
deg=torch.bincount(dst,minlength=n_bkts).float().clamp(min=1)

# Build data
obs_df=pd.read_csv('data/observations_stk.csv')
ts_all=sorted(obs_df['timestep'].unique())[:120]
obs_sample=obs_df[obs_df['timestep'].isin(ts_all)]
sample_rows=[]
for ts in sorted(obs_sample['timestep'].unique()):
    g=obs_sample[obs_sample['timestep']==ts]; oids=sorted(g['observer_id'].unique())
    if len(oids)>50: oids=np.random.choice(oids,50,replace=False)
    sample_rows.append(g[g['observer_id'].isin(oids)])
obs_sample=pd.concat(sample_rows)

def get_feat(obs_sat,t):
    pos=propagate_position(obs_sat['satrec'],t)
    if pos is None: return None
    ora,odec=eci_to_radec(pos)
    from sgp4.api import jday; jd,fr=jday(t.year,t.month,t.day,t.hour,t.minute,t.second)
    e,rv,vv=obs_sat['satrec'].sgp4(jd,fr)
    if e!=0: return None
    rec=obs_sat['satrec']; vx,vy,vz=vv; obs_a=(398600.4418/(rec.nm/60.0)**2)**(1/3)/10000
    oi=np.arctan2(pos[2],np.sqrt(pos[0]**2+pos[1]**2)); th=t.hour+t.minute/60
    speed=np.sqrt(vx**2+vy**2+vz**2)/10
    return [ora/360,(odec+90)/180,np.sin(np.radians(ora)),np.cos(np.radians(ora)),
            np.sin(np.radians(odec)),np.cos(np.radians(odec)),np.sin(oi),np.cos(oi),
            vx/10,vy/10,vz/10,obs_a,rec.ecco,np.sin(rec.inclo),np.cos(rec.inclo),
            np.sin(rec.nodeo),np.cos(rec.nodeo),np.sin(rec.argpo),np.cos(rec.argpo),
            np.sin(rec.mo),np.cos(rec.mo),np.sin(2*np.pi*th/24),np.cos(2*np.pi*th/24),
            obs_a*np.cos(oi),obs_a*np.sin(oi),speed]

samples=[]
for ts in sorted(obs_sample['timestep'].unique()):
    g=obs_sample[obs_sample['timestep']==ts]; t=pd.to_datetime(g['time_utc'].iloc[0]).to_pydatetime()
    for oid in sorted(g['observer_id'].unique()):
        r=g[g['observer_id']==oid]; obs_sat=obs_sats.get(oid)
        if obs_sat is None: continue
        feat=get_feat(obs_sat,t)
        if feat is None: continue
        samples.append((ts,oid,feat,set(int(x) for x in r['target_id'].unique())))

print(f'{len(samples)} samples, {len(samples[0][2])} features')

train_ts=set(ts_all[:int(len(ts_all)*.7)]); test_ts=set(ts_all[int(len(ts_all)*.7):])
X_tr,y_tr,X_te,y_te=[],[],[],[]
for ts,oid,feat,ref in samples:
    vb=set(buckets[tid] for tid in ref if tid<n_tgts); lb=np.zeros(n_bkts,dtype=np.float32)
    for b in vb: lb[b]=1
    if ts in train_ts: X_tr.append(feat); y_tr.append(lb)
    else: X_te.append(feat); y_te.append(lb)
X_tr=np.array(X_tr); y_tr=np.array(y_tr); X_te=np.array(X_te); y_te=np.array(y_te)
print(f'Train: {len(X_tr)}, Test: {len(X_te)}')

# GNN Model
hidden=128; obs_dim=X_tr.shape[1]
obs_enc=nn.Sequential(nn.Linear(obs_dim,hidden),nn.ReLU(),nn.Linear(hidden,hidden))
bkt_enc=nn.Sequential(nn.Linear(6,hidden),nn.ReLU(),nn.Linear(hidden,hidden))
layers=[]
for _ in range(3):
    layers.append((nn.Linear(hidden*2,hidden),nn.Linear(hidden*2,hidden),nn.LayerNorm(hidden)))
scorer=nn.Sequential(nn.Linear(hidden,hidden),nn.ReLU(),nn.Dropout(0.2),nn.Linear(hidden,1))
params=list(obs_enc.parameters())+list(bkt_enc.parameters())+list(scorer.parameters())
for o2b,b2b,n in layers: params+=list(o2b.parameters())+list(b2b.parameters())+list(n.parameters())
opt=torch.optim.Adam(params,lr=1e-3,weight_decay=1e-5)
X_tr_t=torch.tensor(X_tr,dtype=torch.float32); y_tr_t=torch.tensor(y_tr,dtype=torch.float32); X_te_t=torch.tensor(X_te,dtype=torch.float32)

print('\nTraining GNN...')
for ep in range(120):
    B=X_tr_t.shape[0]; o=obs_enc(X_tr_t); b=bkt_enc(centroids_t).unsqueeze(0).expand(B,-1,-1)
    for o2b,b2b,n in layers:
        b=F.relu(o2b(torch.cat([b,o.unsqueeze(1).expand(-1,n_bkts,-1)],-1)))
        msg=b[:,src]; agg=torch.zeros(B,n_bkts,b.shape[-1])
        agg.scatter_add_(1,dst.unsqueeze(0).unsqueeze(-1).expand(B,-1,b.shape[-1]),msg)
        agg=agg/deg.unsqueeze(0).unsqueeze(-1)
        b=n(b+F.relu(b2b(torch.cat([b,agg],-1))))
    scores=scorer(b).squeeze(-1)
    loss=F.binary_cross_entropy_with_logits(scores,y_tr_t,pos_weight=torch.tensor(5.0))
    opt.zero_grad(); loss.backward(); opt.step()
    if (ep+1)%30==0: print(f'  Epoch {ep+1}: Loss={loss.item():.4f}')

# Test
with torch.no_grad():
    B=X_te_t.shape[0]; o=obs_enc(X_te_t); b=bkt_enc(centroids_t).unsqueeze(0).expand(B,-1,-1)
    for o2b,b2b,n in layers:
        b=F.relu(o2b(torch.cat([b,o.unsqueeze(1).expand(-1,n_bkts,-1)],-1)))
        msg=b[:,src]; agg=torch.zeros(B,n_bkts,b.shape[-1])
        agg.scatter_add_(1,dst.unsqueeze(0).unsqueeze(-1).expand(B,-1,b.shape[-1]),msg)
        agg=agg/deg.unsqueeze(0).unsqueeze(-1)
        b=n(b+F.relu(b2b(torch.cat([b,agg],-1))))
    s_gnn=scorer(b).squeeze(-1).numpy()

print(f'\n=== GNN Results (300 buckets, {n_tgts} targets) ===')
for K in [3,5,8,10,15,20]:
    n_hit,total,n_sgp4=0,0,0
    for i in range(len(y_te)):
        tk=set(np.argsort(s_gnn[i])[-K:]); tr=set(np.where(y_te[i]==1)[0])
        if len(tr)>0: n_hit+=1 if len(tr&tk)>0 else 0; total+=1
        n_sgp4+=sum(sizes[b] for b in tk)
    cr=n_hit/max(total,1); ss=(n_tgts*total-n_sgp4)/(n_tgts*total)
    avg_t=n_tgts*(1-ss)/K
    print(f'  K={K:2d}: Recall={cr:.4f}, Saved={ss*100:.0f}%, AvgTgts={avg_t:.0f}')
