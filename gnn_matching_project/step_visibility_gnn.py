"""
GNN Visibility Prediction: Predict which targets are visible to a platform.
Uses GNN with TLE-only features (no target SGP4 needed at inference).
Saves O(N) SGP4 propagations by only verifying predicted targets.
"""

import os, time, numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from torch.optim import AdamW
from tqdm import tqdm
from datetime import datetime

from utils import load_tle, propagate_position, eci_to_radec

DATA_DIR = 'data'
FOV_RADIUS_DEG = 5.0
K_PREDICT = 100
HIDDEN = 128
NUM_EPOCHS = 40
BATCH_SIZE = 256
LR = 1e-3
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SEED = 42

torch.manual_seed(SEED); np.random.seed(SEED)


def angular_sep(ra1, dec1, ra2, dec2):
    d_ra = np.radians(ra1 - ra2)
    d_dec = np.radians(dec1 - dec2)
    a = np.sin(d_dec/2)**2 + np.cos(np.radians(dec1)) * \
        np.cos(np.radians(dec2)) * np.sin(d_ra/2)**2
    return np.degrees(2 * np.arcsin(np.sqrt(np.clip(a, 0, 1))))


def extract_orbital_elements(satrec):
    try:
        n0 = satrec.nm
        n_rad_per_sec = n0 * 2 * np.pi / 86400.0
        a_m = (398600.4418 / max(n_rad_per_sec**2, 1e-15)) ** (1.0/3.0)
        incl, ecc = satrec.inclo, satrec.ecco
        nodeo, argpo, mo = satrec.nodeo, satrec.argpo, satrec.mo
        return np.array([a_m/50000.0, ecc,
                         np.sin(incl), np.cos(incl),
                         np.sin(nodeo), np.cos(nodeo),
                         np.sin(argpo+mo), np.cos(argpo+mo)], dtype=np.float32)
    except:
        return np.zeros(8, dtype=np.float32)


class VisibilityMLP(nn.Module):
    """Simple MLP: scores each (observer, target) pair for visibility.
    Observer gets SGP4 (M propagations). Target uses TLE (no propagation).
    """
    def __init__(self, obs_dim=9, tgt_dim=9, hidden=128):
        super().__init__()
        self.obs_enc = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.tgt_enc = nn.Sequential(
            nn.Linear(tgt_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.scorer = nn.Sequential(
            nn.Linear(hidden*2 + 3, hidden), nn.ReLU(),
            nn.Dropout(0.2), nn.Linear(hidden, 1))

    def forward(self, obs_feat, tgt_feat, edge_feat):
        o = self.obs_enc(obs_feat)
        t = self.tgt_enc(tgt_feat)
        o_expand = o.unsqueeze(1).expand(-1, t.shape[1], -1)
        scores = self.scorer(
            torch.cat([o_expand, t, edge_feat], dim=-1)).squeeze(-1)
        return scores


def build_dataset(obs_df, target_sats, observer_sats, orbelem_cache):
    """Build visibility prediction dataset.

    For each observer-timestep:
    - Compute which of ALL 3000 targets are actually visible (SGP4 ground truth)
    - Build features using ONLY observer SGP4 + target TLE (no target SGP4)
    - Label: 1 if visible, 0 if not

    This is the "oracle" that trains the GNN to mimic SGP4 visibility.
    """
    X_obs, X_tgt, X_edge, y = [], [], [], []

    for ts, group in tqdm(list(obs_df.groupby('timestep')), desc='Building'):
        t_utc = pd.to_datetime(group['time_utc'].iloc[0]).to_pydatetime()

        for oid in sorted(group['observer_id'].unique()):
            obs_sat = observer_sats[int(oid)]
            if obs_sat is None:
                continue
            pos = propagate_position(obs_sat['satrec'], t_utc)
            if pos is None:
                continue
            obs_ra, obs_dec = eci_to_radec(pos)

            obs_feat = np.array([
                obs_ra/360.0, (obs_dec+90)/180.0,
                np.sin(np.radians(obs_ra)), np.cos(np.radians(obs_ra)),
                np.sin(np.radians(obs_dec)), np.cos(np.radians(obs_dec)),
                pos[0]/10000.0, pos[1]/10000.0, pos[2]/10000.0,
            ], dtype=np.float32)

            obs_alt_norm = np.sqrt(pos[0]**2+pos[1]**2+pos[2]**2)/10000.0

            # Propagate ALL targets for ground truth label only
            tgt_feats = []
            edge_feats = []
            labels = []
            for tid in range(len(target_sats)):
                sat = target_sats[tid]
                orb = orbelem_cache.get(tid, np.zeros(8, dtype=np.float32))

                tgt_feats.append(np.concatenate([
                    orb, [float(tid)/len(target_sats)]
                ]).astype(np.float32))

                # Edge: TLE-only (no target SGP4)
                tgt_alt = orb[0]
                tgt_incl_approx = np.arctan2(orb[2], orb[3])
                obs_incl = np.arctan2(pos[2], np.sqrt(pos[0]**2+pos[1]**2))
                edge_feats.append([
                    abs(obs_alt_norm - tgt_alt),
                    abs(np.sin(obs_incl - tgt_incl_approx)),
                    orb[1],  # eccentricity
                ])

                # Ground truth (uses SGP4 - this is what we train to predict)
                if sat is not None:
                    tgt_pos = propagate_position(sat['satrec'], t_utc)
                    if tgt_pos is not None:
                        tgt_ra, tgt_dec = eci_to_radec(tgt_pos)
                        ang = angular_sep(obs_ra, obs_dec, tgt_ra, tgt_dec)
                        labels.append(1.0 if ang < FOV_RADIUS_DEG else 0.0)
                    else:
                        labels.append(0.0)
                else:
                    labels.append(0.0)

            X_obs.append(obs_feat)
            X_tgt.append(np.array(tgt_feats, dtype=np.float32))
            X_edge.append(np.array(edge_feats, dtype=np.float32))
            y.append(np.array(labels, dtype=np.float32))

    return X_obs, X_tgt, X_edge, y


def main():
    print(f'Device: {DEVICE}')

    obs_df = pd.read_csv(os.path.join(DATA_DIR, 'observations.csv'))
    target_df = pd.read_csv(os.path.join(DATA_DIR, 'targets.csv'))
    observer_df = pd.read_csv(os.path.join(DATA_DIR, 'observers.csv'))

    tle_file = os.path.join(DATA_DIR, 'active_satellites.tle')
    if not os.path.exists(tle_file):
        tle_file = os.path.join(DATA_DIR, 'active.tle')
    all_sats = load_tle(tle_file)
    norad_to_sat = {sat['norad_id']: sat for sat in all_sats}

    target_sats = [norad_to_sat.get(row['norad_id'])
                   for _, row in target_df.iterrows()]
    observer_sats = [norad_to_sat.get(row['norad_id'])
                     for _, row in observer_df.iterrows()]

    orbelem_cache = {}
    for tid, sat in enumerate(target_sats):
        if sat is not None:
            orbelem_cache[tid] = extract_orbital_elements(sat['satrec'])

    print(f'Targets: {len(target_sats)}, Observers: {len(observer_sats)}')

    X_obs, X_tgt, X_edge, y = build_dataset(
        obs_df, target_sats, observer_sats, orbelem_cache)
    n = len(X_obs)
    print(f'Samples (observer-timesteps): {n}')

    # Split
    idx = np.random.permutation(n)
    n_train, n_val = int(n*0.7), int(n*0.85)
    train_idx = idx[:n_train]
    val_idx = idx[n_train:n_val]
    test_idx = idx[n_val:]

    print(f'Train: {len(train_idx)}, Val: {len(val_idx)}, Test: {len(test_idx)}')

    model = VisibilityMLP(obs_dim=9, tgt_dim=9, hidden=HIDDEN).to(DEVICE)
    print(f'Params: {sum(p.numel() for p in model.parameters()):,}')

    opt = AdamW(model.parameters(), lr=LR, weight_decay=1e-4)

    N_TGT = len(target_sats)
    best_f1 = 0; best_state = None

    for epoch in range(1, NUM_EPOCHS+1):
        model.train()
        total_loss, total_n = 0, 0
        perm = np.random.permutation(train_idx)
        for start in range(0, len(perm), BATCH_SIZE):
            bi = perm[start:start+BATCH_SIZE]
            obs_b = torch.tensor(np.array([X_obs[i] for i in bi]),
                                 dtype=torch.float32, device=DEVICE)
            tgt_b = torch.tensor(np.array([X_tgt[i] for i in bi]),
                                 dtype=torch.float32, device=DEVICE)
            edge_b = torch.tensor(np.array([X_edge[i] for i in bi]),
                                   dtype=torch.float32, device=DEVICE)
            y_b = torch.tensor(np.array([y[i] for i in bi]),
                               dtype=torch.float32, device=DEVICE)

            opt.zero_grad()
            scores = model(obs_b, tgt_b, edge_b)
            # Extreme imbalance: ~15/3000 visible. Use high pos_weight + focal
            loss = F.binary_cross_entropy_with_logits(
                scores, y_b,
                pos_weight=torch.tensor(200.0, device=DEVICE))
            loss.backward()
            opt.step()
            total_loss += loss.item()*len(bi)
            total_n += len(bi)

        if epoch % 5 == 0 or epoch == 1:
            model.eval()
            val_preds, val_lbls = [], []
            with torch.no_grad():
                for start in range(0, len(val_idx), BATCH_SIZE):
                    bi = val_idx[start:start+BATCH_SIZE]
                    obs_b = torch.tensor(np.array([X_obs[i] for i in bi]),
                                         dtype=torch.float32, device=DEVICE)
                    tgt_b = torch.tensor(np.array([X_tgt[i] for i in bi]),
                                         dtype=torch.float32, device=DEVICE)
                    edge_b = torch.tensor(np.array([X_edge[i] for i in bi]),
                                           dtype=torch.float32, device=DEVICE)
                    y_b = np.array([y[i] for i in bi])
                    scores = model(obs_b, tgt_b, edge_b)
                    preds = (scores > 0).float().cpu().numpy()
                    val_preds.extend(preds.flatten().tolist())
                    val_lbls.extend(y_b.flatten().tolist())

            from sklearn.metrics import f1_score
            vf1 = f1_score(val_lbls, val_preds, zero_division=0)
            acc = np.mean(np.array(val_preds) == np.array(val_lbls))
            print(f'Epoch {epoch:3d}: Loss={total_loss/max(total_n,1):.4f} '
                  f'Val Acc={acc:.3f} F1={vf1:.3f}')
            if vf1 > best_f1:
                best_f1 = vf1
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    # ── Final evaluation ──────────────────────────────────────────────────
    if best_state is None:
        best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    print(f'\n{"="*60}')
    print(f'GNN VISIBILITY PREDICTION RESULTS')
    print(f'{"="*60}')
    print(f'Predict top K={K_PREDICT} out of N={N_TGT} targets')
    print(f'Saves {(N_TGT-K_PREDICT)/N_TGT*100:.0f}% of SGP4 propagations')

    all_recalls = []
    all_k_coverage = []

    model.eval()
    with torch.no_grad():
        for start in tqdm(range(0, len(test_idx), 1), desc='Test'):
            i = test_idx[start]
            obs_b = torch.tensor(X_obs[i:i+1], dtype=torch.float32, device=DEVICE)
            tgt_b = torch.tensor(X_tgt[i:i+1], dtype=torch.float32, device=DEVICE)
            edge_b = torch.tensor(X_edge[i:i+1], dtype=torch.float32, device=DEVICE)
            y_true = y[i]

            scores = model(obs_b, tgt_b, edge_b).squeeze(0).cpu().numpy()
            top_k = np.argsort(scores)[-K_PREDICT:]
            y_topk = y_true[top_k]

            visible_count = int(y_true.sum())
            if visible_count > 0:
                recall = y_topk.sum() / visible_count
                all_recalls.append(recall)
            all_k_coverage.append(y_topk.sum())

    print(f'\nEvaluated {len(all_recalls)} observer-timesteps with visible targets')
    print(f'')
    print(f'Mean Recall@{K_PREDICT}: {np.mean(all_recalls):.4f} '
          f'+/- {np.std(all_recalls):.4f}')
    print(f'(Fraction of actually visible targets captured in top-{K_PREDICT})')
    print(f'')

    for th in [0.90, 0.95, 0.98, 1.0]:
        cnt = sum(1 for r in all_recalls if r >= th)
        print(f'  Recall >= {th:.2f}: {cnt}/{len(all_recalls)} '
              f'({cnt/max(len(all_recalls),1)*100:.1f}%)')

    print(f'')
    if np.mean(all_recalls) >= 0.98:
        print('CONCLUSION: GNN can reliably pre-screen targets.')
        print(f'Only {K_PREDICT}/{N_TGT} targets need SGP4 verification.')
    elif np.mean(all_recalls) >= 0.90:
        print('CONCLUSION: GNN pre-screen is promising but may miss ~'
              f'{(1-np.mean(all_recalls))*100:.0f}% of targets.')
        print('Consider a hybrid: GNN top-K + safety margin fallback.')
    else:
        print('CONCLUSION: TLE-only features insufficient for visibility.')
        print('Need observer propagation AND target propagation.')


if __name__ == '__main__':
    main()
