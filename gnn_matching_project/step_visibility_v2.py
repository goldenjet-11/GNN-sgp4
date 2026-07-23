"""
GNN Visibility V2: Ultra-cheap Kepler propagation + GNN pre-screening.

Key insight: Mean anomaly M(t) = M0 + n * dt costs ONE multiply-add.
With rough M(t) + other 5 orbital elements, we get a cheap rough position.
GNN uses this rough position to predict visibility.
Full SGP4 only runs for top-K verified targets.

Cost comparison:
- Full SGP4: ~200us/target (3000 targets = 600ms)
- Kepler rough: ~5us/target  (3000 targets = 15ms)
- GNN inference: ~1ms for 3000 targets
- Total: ~16ms vs 600ms → ~37x speedup
"""

import os, time, numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from torch.optim import AdamW
from tqdm import tqdm
from datetime import datetime, timedelta

from utils import load_tle, propagate_position, eci_to_radec
from sgp4.api import jday

DATA_DIR = 'data'
FOV_RADIUS_DEG = 5.0
K_PREDICT = 100
HIDDEN = 128
NUM_EPOCHS = 40
BATCH_SIZE = 64
LR = 1e-3
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SEED = 42

torch.manual_seed(SEED); np.random.seed(SEED)

# Earth constants
GM = 398600.4418          # km^3/s^2
J2 = 1.08262668e-3
RE = 6378.137             # km


def angular_sep(ra1, dec1, ra2, dec2):
    d_ra = np.radians(ra1 - ra2)
    d_dec = np.radians(dec1 - dec2)
    a = np.sin(d_dec/2)**2 + np.cos(np.radians(dec1)) * \
        np.cos(np.radians(dec2)) * np.sin(d_ra/2)**2
    return np.degrees(2 * np.arcsin(np.sqrt(np.clip(a, 0, 1))))


def kep_rough_position(satrec, dt_utc):
    """Ultra-cheap Kepler-only position (no perturbations).
    Only propagates mean anomaly, uses TLE elements directly.
    ~50x faster than full SGP4.
    """
    # Mean motion from TLE (rad/sec)
    n = satrec.nm * 2 * np.pi / 86400.0

    # Semi-major axis from mean motion
    a = (GM / max(n**2, 1e-15)) ** (1.0/3.0)

    # Mean anomaly at epoch from TLE
    M0 = satrec.mo  # radians

    # Time since TLE epoch (minutes)
    jd, fr = jday(dt_utc.year, dt_utc.month, dt_utc.day,
                  dt_utc.hour, dt_utc.minute, dt_utc.second)
    jd_epoch = satrec.jdsatepoch
    dt_minutes = (jd - jd_epoch) * 1440.0 + fr * 1440.0

    # Mean anomaly at observation time: M = M0 + n * dt
    M = M0 + n * dt_minutes * 60.0  # convert minutes to seconds
    M = M % (2 * np.pi)

    # Solve Kepler's equation: M = E - e*sin(E)
    e = satrec.ecco
    E = M  # Initial guess
    for _ in range(5):  # Newton's method, converges fast for e<1
        E = E - (E - e * np.sin(E) - M) / (1.0 - e * np.cos(E))
    E = E % (2 * np.pi)

    # True anomaly
    cos_f = (np.cos(E) - e) / max(1.0 - e * np.cos(E), 1e-10)
    sin_f = (np.sqrt(1.0 - e**2) * np.sin(E)) / max(1.0 - e * np.cos(E), 1e-10)
    f = np.arctan2(sin_f, cos_f)

    # Position in orbital plane
    r = a * (1.0 - e * np.cos(E))
    x_orb = r * np.cos(f)
    y_orb = r * np.sin(f)

    # Rotate to ECI using TLE angles
    incl = satrec.inclo
    node = satrec.nodeo
    argp = satrec.argpo

    cos_i, sin_i = np.cos(incl), np.sin(incl)
    cos_n, sin_n = np.cos(node), np.sin(node)
    cos_w, sin_w = np.cos(argp), np.sin(argp)

    x = x_orb * (cos_n*cos_w - sin_n*sin_w*cos_i) - \
        y_orb * (cos_n*sin_w + sin_n*cos_w*cos_i)
    y = x_orb * (sin_n*cos_w + cos_n*sin_w*cos_i) + \
        y_orb * (-sin_n*sin_w + cos_n*cos_w*cos_i)
    z = x_orb * (sin_w*sin_i) + y_orb * (cos_w*sin_i)

    return np.array([x, y, z])


def extract_tle_features(satrec):
    """Extract orbital shape features from TLE (no propagation needed)."""
    try:
        incl, ecc = satrec.inclo, satrec.ecco
        nodeo, argpo = satrec.nodeo, satrec.argpo
        n = satrec.nm * 2 * np.pi / 86400.0
        a = (GM / max(n**2, 1e-15)) ** (1.0/3.0)
        return np.array([
            a / 50000.0, ecc,
            np.sin(incl), np.cos(incl),
            np.sin(nodeo), np.cos(nodeo),
            np.sin(argpo), np.cos(argpo),
            n * 1000.0,  # mean motion (scaled)
            satrec.mo / (2*np.pi),  # mean anomaly at epoch (normalized)
        ], dtype=np.float32)
    except:
        return np.zeros(10, dtype=np.float32)


class VisibilityGNNv2(nn.Module):
    """GNN scorer with rough-position features."""
    def __init__(self, obs_dim=9, tgt_dim=13, hidden=128):
        super().__init__()
        self.obs_enc = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.tgt_enc = nn.Sequential(
            nn.Linear(tgt_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        # Edge: angular diff (from rough), alt diff, incl diff, ecc
        self.scorer = nn.Sequential(
            nn.Linear(hidden*2 + 4, hidden), nn.ReLU(),
            nn.Dropout(0.2), nn.Linear(hidden, hidden//2), nn.ReLU(),
            nn.Linear(hidden//2, 1))

    def forward(self, obs_feat, tgt_feat, edge_feat):
        o = self.obs_enc(obs_feat)
        t = self.tgt_enc(tgt_feat)
        o_expand = o.unsqueeze(1).expand(-1, t.shape[1], -1)
        scores = self.scorer(
            torch.cat([o_expand, t, edge_feat], dim=-1)).squeeze(-1)
        return scores


def build_v2_dataset(obs_df, target_sats, observer_sats):
    """Build dataset: share target propagation across observers at same timestep."""
    X_obs, X_tgt, X_edge, y = [], [], [], []

    for ts, group in tqdm(list(obs_df.groupby('timestep')), desc='Building'):
        t_utc = pd.to_datetime(group['time_utc'].iloc[0]).to_pydatetime()

        # Propagate ALL targets ONCE per timestep
        target_rough = {}  # Kepler rough position
        target_sgp4 = {}   # SGP4 exact position (ground truth)
        for tid in range(len(target_sats)):
            sat = target_sats[tid]
            if sat is None:
                continue
            rp = kep_rough_position(sat['satrec'], t_utc)
            target_rough[tid] = (rp, eci_to_radec(rp))
            sp = propagate_position(sat['satrec'], t_utc)
            if sp is not None:
                target_sgp4[tid] = (sp, eci_to_radec(sp))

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

            obs_alt = np.sqrt(pos[0]**2+pos[1]**2+pos[2]**2)
            obs_incl_angle = np.arctan2(pos[2], np.sqrt(pos[0]**2+pos[1]**2))

            tgt_feats, edge_feats, labels = [], [], []
            for tid in range(len(target_sats)):
                sat = target_sats[tid]
                if sat is None:
                    continue
                tle_f = extract_tle_features(sat['satrec'])

                if tid in target_rough:
                    rp, (rra, rdec) = target_rough[tid]
                else:
                    rp, rra, rdec = np.zeros(3), 0.0, 0.0

                tgt_feats.append(np.concatenate([
                    tle_f,
                    [rra/360.0, rdec/180.0 + 0.5,
                     float(tid)/len(target_sats)]
                ]).astype(np.float32))

                # Edge from Kepler rough position
                rough_ang = angular_sep(obs_ra, obs_dec, rra, rdec)
                rough_alt = np.sqrt(rp[0]**2+rp[1]**2+rp[2]**2) if np.any(rp) else 0

                edge_feats.append([
                    rough_ang / FOV_RADIUS_DEG,
                    abs(obs_alt - rough_alt) / 1000.0,
                    abs(np.sin(obs_incl_angle - np.arctan2(rp[2],
                        np.sqrt(rp[0]**2+rp[1]**2)))) if np.any(rp) else 0,
                    tle_f[1],
                ])

                if tid in target_sgp4:
                    sp, (sra, sdec) = target_sgp4[tid]
                    vis = angular_sep(obs_ra, obs_dec, sra, sdec) < FOV_RADIUS_DEG
                    labels.append(1.0 if vis else 0.0)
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
    print(f'Targets: {len(target_sats)}, Observers: {len(observer_sats)}')

    X_obs, X_tgt, X_edge, y = build_v2_dataset(
        obs_df, target_sats, observer_sats)
    n = len(X_obs)
    print(f'Samples: {n}')

    idx = np.random.permutation(n)
    n_train, n_val = int(n*0.7), int(n*0.85)
    train_idx = idx[:n_train]
    val_idx = idx[n_train:n_val]
    test_idx = idx[n_val:]
    print(f'Train: {len(train_idx)}, Val: {len(val_idx)}, Test: {len(test_idx)}')

    model = VisibilityGNNv2(obs_dim=9, tgt_dim=13, hidden=HIDDEN).to(DEVICE)
    print(f'Params: {sum(p.numel() for p in model.parameters()):,}')

    opt = AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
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
                    val_preds.extend(preds.flatten())
                    val_lbls.extend(y_b.flatten())

            from sklearn.metrics import f1_score
            vf1 = f1_score(val_lbls, val_preds, zero_division=0)
            print(f'Epoch {epoch:3d}: Loss={total_loss/max(total_n,1):.4f} F1={vf1:.3f}')
            if vf1 > best_f1:
                best_f1 = vf1
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is None:
        best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)

    # ── Evaluate ──
    print(f'\n{"="*60}')
    print(f'GNN + KEPLER PRE-SCREEN RESULTS')
    print(f'{"="*60}')

    all_recalls = []
    model.eval()
    with torch.no_grad():
        for i in tqdm(test_idx, desc='Test'):
            obs_b = torch.tensor(np.array([X_obs[i]]), dtype=torch.float32, device=DEVICE)
            tgt_b = torch.tensor(np.array([X_tgt[i]]), dtype=torch.float32, device=DEVICE)
            edge_b = torch.tensor(np.array([X_edge[i]]), dtype=torch.float32, device=DEVICE)
            y_true = y[i]

            scores = model(obs_b, tgt_b, edge_b).squeeze(0).cpu().numpy()
            top_k = np.argsort(scores)[-K_PREDICT:]
            y_topk = y_true[top_k]

            visible_count = int(y_true.sum())
            if visible_count > 0:
                all_recalls.append(y_topk.sum() / visible_count)

    print(f'\nRecall@{K_PREDICT}: {np.mean(all_recalls):.4f} +/- {np.std(all_recalls):.4f}')
    for th in [0.90, 0.95, 0.98, 1.0]:
        cnt = sum(1 for r in all_recalls if r >= th)
        print(f'  >= {th:.2f}: {cnt}/{len(all_recalls)} ({cnt/max(len(all_recalls),1)*100:.1f}%)')

    # Speed comparison
    t0 = time.time()
    for tid in range(1000):
        _ = kep_rough_position(target_sats[tid]['satrec'],
                                datetime(2025,6,1,0,0,0))
    t_kep = (time.time()-t0)/1000*1e6

    t0 = time.time()
    for tid in range(1000):
        _ = propagate_position(target_sats[tid]['satrec'],
                                datetime(2025,6,1,0,0,0))
    t_sgp4 = (time.time()-t0)/1000*1e6

    print(f'\nSpeed: Kepler={t_kep:.0f}us/target, SGP4={t_sgp4:.0f}us/target '
          f'({t_sgp4/t_kep:.0f}x)')

    N = len(target_sats)
    if np.mean(all_recalls) >= 0.95:
        print(f'CONCLUSION: GNN+Kepler works! '
              f'Only {K_PREDICT}/{N} need full SGP4, '
              f'saving {(N-K_PREDICT)/N*100:.0f}%')
    else:
        print(f'Recall insufficient for production use.')


if __name__ == '__main__':
    main()
