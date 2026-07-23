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

obs_df=pd.read_csv('data/observations_dense.csv'); obs_df=obs_df[obs_df['target_id']<n_tgts]
X_obs,y_data_all=[],[]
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
        vx,vy,vz=vv; rec=obs_sat['satrec']
        obs_a=(398600.4418/(rec.nm/60.0)**2)**(1/3)/10000; th=t.hour+t.minute/60
        feat=[ora/360,(odec+90)/180,np.sin(np.radians(ora)),np.cos(np.radians(ora)),np.sin(np.radians(odec)),np.cos(np.radians(odec)),np.sin(oi),np.cos(oi),vx/10,vy/10,vz/10,obs_a,rec.ecco,np.sin(rec.inclo),np.cos(rec.inclo),np.sin(rec.nodeo),np.cos(rec.nodeo),np.sin(2*np.pi*th/24),np.cos(2*np.pi*th/24)]
        X_obs.append(feat); y_data_all.append((set(int(x) for x in r['target_id'].unique()),ora,odec))

X_obs=np.array(X_obs,dtype=np.float32)
print(f'Data: {len(X_obs)} samples, {X_obs.shape[1]} features')

n=len(X_obs); idx=np.random.permutation(n)
X_tr,y_tr_ref=X_obs[idx[:int(n*.7)]],[y_data_all[i] for i in idx[:int(n*.7)]]
X_te,y_te_ref=X_obs[idx[int(n*.7):]],[y_data_all[i] for i in idx[int(n*.7):]]

results=[]

for n_bkts in [50, 75, 100]:
    kmeans=KMeans(n_clusters=n_bkts,random_state=42,n_init=10)
    buckets=kmeans.fit_predict(X_orb)
    centroids_t=torch.tensor(kmeans.cluster_centers_,dtype=torch.float32)
    sizes=np.bincount(buckets)

    nbrs=NearestNeighbors(n_neighbors=6,metric='cosine'); nbrs.fit(kmeans.cluster_centers_)
    bkt_edges=[]
    for b in range(n_bkts):
        nb=nbrs.kneighbors([kmeans.cluster_centers_[b]],return_distance=False)[0]
        for nbb in nb:
            if nbb!=b: bkt_edges.append([b,nbb])
    bkt_edges_t=torch.tensor(bkt_edges,dtype=torch.long)

    y_tr=np.zeros((len(y_tr_ref),n_bkts),dtype=np.float32)
    y_te=np.zeros((len(y_te_ref),n_bkts),dtype=np.float32)
    for i,(ref,_,_) in enumerate(y_tr_ref):
        for b in set(buckets[tid] for tid in ref if tid<n_tgts): y_tr[i,b]=1
    for i,(ref,_,_) in enumerate(y_te_ref):
        for b in set(buckets[tid] for tid in ref if tid<n_tgts): y_te[i,b]=1

    class ObserverBucketGNN(nn.Module):
        def __init__(self,obs_dim,bkt_dim,n_bkts,hidden=128,layers=3):
            super().__init__()
            self.obs_enc=nn.Sequential(nn.Linear(obs_dim,hidden),nn.ReLU(),nn.Linear(hidden,hidden))
            self.bkt_enc=nn.Sequential(nn.Linear(bkt_dim,hidden),nn.ReLU(),nn.Linear(hidden,hidden))
            self.gnn_layers=nn.ModuleList()
            for _ in range(layers):
                self.gnn_layers.append(nn.ModuleDict({
                    'obs_to_bkt':nn.Linear(hidden*2,hidden),
                    'bkt_update':nn.Linear(hidden*2,hidden),
                    'norm':nn.LayerNorm(hidden),
                }))
            self.scorer=nn.Sequential(nn.Linear(hidden,hidden),nn.ReLU(),nn.Dropout(0.2),nn.Linear(hidden,1))
            self.dropout=nn.Dropout(0.2)

        def forward(self, obs):
            B=obs.shape[0]
            o=self.obs_enc(obs)
            b=self.bkt_enc(centroids_t).unsqueeze(0).expand(B,-1,-1)
            src,dst=bkt_edges_t[:,0],bkt_edges_t[:,1]

            for layer in self.gnn_layers:
                obs_exp=o.unsqueeze(1).expand(-1,n_bkts,-1)
                b=F.relu(layer['obs_to_bkt'](torch.cat([b,obs_exp],-1)))

                msg=b[:,src]
                agg=torch.zeros(B,n_bkts,b.shape[-1])
                agg.scatter_add_(1,dst.unsqueeze(0).unsqueeze(-1).expand(B,-1,b.shape[-1]),msg)
                deg=torch.bincount(dst,minlength=n_bkts).float().clamp(min=1)
                agg=agg/deg.unsqueeze(0).unsqueeze(-1)
                b=layer['norm'](b+F.relu(layer['bkt_update'](torch.cat([b,agg],-1))))
                b=self.dropout(b)

            return self.scorer(b).squeeze(-1)

    model=ObserverBucketGNN(obs_dim=X_tr.shape[1],bkt_dim=6,n_bkts=n_bkts)
    opt=torch.optim.Adam(model.parameters(),lr=1e-3,weight_decay=1e-5)
    X_tr_t=torch.tensor(X_tr); y_tr_t=torch.tensor(y_tr); X_te_t=torch.tensor(X_te)

    for ep in range(80):
        model.train()
        loss=F.binary_cross_entropy_with_logits(model(X_tr_t),y_tr_t,pos_weight=torch.tensor(5.0))
        opt.zero_grad(); loss.backward(); opt.step()

    model.eval()
    with torch.no_grad(): s_te=model(X_te_t).numpy()

    for K in range(max(3,n_bkts//10),n_bkts//2+1,max(2,n_bkts//15)):
        n_hit,n_vis,total,n_sgp4=0,0,0,0
        for i in range(len(y_te)):
            ref,_,_=y_te_ref[i]
            tk=set(np.argsort(s_te[i])[-K:])
            pred_tids=[tid for tid in range(n_tgts) if buckets[tid] in tk]
            n_sgp4+=len(pred_tids)
            if len(set(pred_tids)&ref)>0: n_hit+=1
            if len(ref)>0: n_vis+=1; total+=1
        cr=n_hit/max(n_vis,1); ss=(n_tgts*total-n_sgp4)/(n_tgts*total)
        results.append({'model':'GNN-Graph','buckets':n_bkts,'K':K,'recall':cr,'sgp4_saved':ss})

results.sort(key=lambda r: r['recall']*r['sgp4_saved'], reverse=True)
print(f'\n=== GNN-Graph Results ===')
for r in results[:12]:
    print(f'Bkts={r["buckets"]} K={r["K"]:3d}: Recall={r["recall"]:.3f}, Saved={r["sgp4_saved"]*100:.0f}%')
json.dump(results, open('data/gnn_graph_results.json','w'))
print('Saved.')
