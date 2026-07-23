"""
Step 3-4 combined: Build pairwise dataset and train MLP matching model.

Approach: For each observation, create (obs, candidate_target) pairs.
MLP scores each pair, softmax over candidates, cross-entropy loss.
Much simpler than GNN and avoids PyG dependency.
"""

import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import Dataset, DataLoader
from datetime import datetime
from tqdm import tqdm

from utils import load_tle, propagate_position, eci_to_radec

# ── Config ───────────────────────────────────────────────────────────────────
DATA_DIR = 'data'
K_CANDIDATES = 50
HIDDEN_DIM = 256
NUM_EPOCHS = 50
BATCH_SIZE = 32
LR = 3e-4
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SEED = 42
# ──────────────────────────────────────────────────────────────────────────────

torch.manual_seed(SEED)
np.random.seed(SEED)


def angular_sep(ra1, dec1, ra2, dec2):
    d_ra = np.radians(ra1 - ra2)
    d_dec = np.radians(dec1 - dec2)
    a = np.sin(d_dec / 2) ** 2 + np.cos(np.radians(dec1)) * \
        np.cos(np.radians(dec2)) * np.sin(d_ra / 2) ** 2
    return np.degrees(2 * np.arcsin(np.sqrt(np.clip(a, 0, 1))))


class PairwiseMatchingModel(nn.Module):
    """MLP that scores (observation, target) pairs."""
    def __init__(self, obs_dim=7, tgt_dim=7, hidden=256):
        super().__init__()
        self.obs_enc = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 128),
        )
        self.tgt_enc = nn.Sequential(
            nn.Linear(tgt_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 128),
        )
        self.scorer = nn.Sequential(
            nn.Linear(128 * 2 + 3, hidden), nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, hidden // 2), nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, obs_feat, tgt_feat, edge_feat):
        """obs_feat: [B, K, 7], tgt_feat: [B, K, 7], edge_feat: [B, K, 3]"""
        B, K, _ = obs_feat.shape
        o = self.obs_enc(obs_feat)  # [B, K, 128]
        t = self.tgt_enc(tgt_feat)  # [B, K, 128]
        combined = torch.cat([o, t, edge_feat], dim=-1)  # [B, K, 259]
        scores = self.scorer(combined).squeeze(-1)  # [B, K]
        return scores


def featurize_obs(ra, dec):
    return np.array([ra / 360.0, (dec + 90) / 180.0,
                     np.sin(np.radians(ra)), np.cos(np.radians(ra)),
                     np.sin(np.radians(dec)), np.cos(np.radians(dec)), 0.0],
                    dtype=np.float32)


def featurize_tgt(ra, dec, tid_norm):
    return np.array([ra / 360.0, (dec + 90) / 180.0,
                     np.sin(np.radians(ra)), np.cos(np.radians(ra)),
                     np.sin(np.radians(dec)), np.cos(np.radians(dec)), tid_norm],
                    dtype=np.float32)


def build_dataset(obs_df, target_sats, n_targets_global):
    """Build pairwise matching dataset.

    Each sample: (obs_features [K,7], tgt_features [K,7], edge_features [K,3], label)
    """
    samples = []

    for ts, group in tqdm(list(obs_df.groupby('timestep')), desc='Building dataset'):
        t_utc = pd.to_datetime(group['time_utc'].iloc[0]).to_pydatetime()

        # Propagate all targets
        target_radec = {}
        for tid, sat in enumerate(target_sats):
            if sat is None:
                continue
            pos = propagate_position(sat['satrec'], t_utc)
            if pos is not None:
                ra, dec = eci_to_radec(pos)
                target_radec[tid] = (ra, dec)

        for _, row in group.iterrows():
            obs_ra, obs_dec = row['ra_obs'], row['dec_obs']
            true_tid = int(row['target_id'])

            # Find K nearest targets
            candidates = []
            for tid, (tgt_ra, tgt_dec) in target_radec.items():
                ang_dist = angular_sep(obs_ra, obs_dec, tgt_ra, tgt_dec)
                candidates.append((tid, tgt_ra, tgt_dec, ang_dist))

            candidates.sort(key=lambda x: x[3])
            top_k = candidates[:K_CANDIDATES]

            # Ensure true target is included
            if true_tid not in [c[0] for c in top_k]:
                # Find and add
                for c in candidates:
                    if c[0] == true_tid:
                        top_k[-1] = c
                        break

            # Build feature arrays
            obs_feats = []
            tgt_feats = []
            edge_feats = []
            label_idx = -1

            for rank, (tid, tgt_ra, tgt_dec, ang_dist) in enumerate(top_k):
                obs_feats.append(featurize_obs(obs_ra, obs_dec))
                tgt_feats.append(featurize_tgt(tgt_ra, tgt_dec, tid / n_targets_global))
                norm_ang = np.clip(ang_dist / 5.0, 0, 1.0)
                edge_feats.append([ang_dist, norm_ang, 1.0 / (rank + 1)])

                if tid == true_tid:
                    label_idx = rank

            if label_idx < 0:
                continue  # Shouldn't happen but skip

            samples.append({
                'obs': np.array(obs_feats, dtype=np.float32),
                'tgt': np.array(tgt_feats, dtype=np.float32),
                'edge': np.array(edge_feats, dtype=np.float32),
                'label': label_idx,
            })

    return samples


class MatchingDataset(Dataset):
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        return (torch.tensor(s['obs']), torch.tensor(s['tgt']),
                torch.tensor(s['edge']), s['label'])


def collate_fn(batch):
    return (torch.stack([b[0] for b in batch]),
            torch.stack([b[1] for b in batch]),
            torch.stack([b[2] for b in batch]),
            torch.tensor([b[3] for b in batch], dtype=torch.long))


def train_epoch(model, loader, opt, device):
    model.train()
    total_loss, correct, total = 0, 0, 0
    for obs, tgt, edge, labels in loader:
        obs, tgt, edge, labels = obs.to(device), tgt.to(device), edge.to(device), labels.to(device)
        opt.zero_grad()
        scores = model(obs, tgt, edge)
        loss = F.cross_entropy(scores, labels)
        loss.backward()
        opt.step()
        pred = scores.argmax(dim=1)
        correct += (pred == labels).sum().item()
        total += len(labels)
        total_loss += loss.item() * len(labels)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    for obs, tgt, edge, labels in loader:
        obs, tgt, edge = obs.to(device), tgt.to(device), edge.to(device)
        scores = model(obs, tgt, edge)
        pred = scores.argmax(dim=1)
        all_preds.extend(pred.cpu().tolist())
        all_labels.extend(labels.tolist())

    from sklearn.metrics import precision_score, recall_score, f1_score
    a = np.array(all_preds)
    b = np.array(all_labels)
    return {
        'accuracy': np.mean(a == b),
        'precision': precision_score(b, a, average='weighted', zero_division=0),
        'recall': recall_score(b, a, average='weighted', zero_division=0),
        'f1': f1_score(b, a, average='weighted', zero_division=0),
    }


def main():
    print(f'Device: {DEVICE}')

    # Load data
    obs_df = pd.read_csv(os.path.join(DATA_DIR, 'observations.csv'))
    target_df = pd.read_csv(os.path.join(DATA_DIR, 'targets.csv'))

    tle_file = os.path.join(DATA_DIR, 'active_satellites.tle')
    if not os.path.exists(tle_file):
        tle_file = os.path.join(DATA_DIR, 'active.tle')
    all_sats = load_tle(tle_file)
    norad_to_sat = {sat['norad_id']: sat for sat in all_sats}

    target_sats = [norad_to_sat.get(row['norad_id']) for _, row in target_df.iterrows()]
    valid_tids = {i for i, s in enumerate(target_sats) if s is not None}
    obs_df = obs_df[obs_df['target_id'].isin(valid_tids)].copy()
    n_targets_global = len(target_sats)

    print(f'Observations: {len(obs_df)}, Targets: {n_targets_global}')

    # Build dataset
    samples = build_dataset(obs_df, target_sats, n_targets_global)
    print(f'Samples: {len(samples)}')

    # Split by timestep
    timesteps = sorted(obs_df['timestep'].unique())
    np.random.seed(SEED)
    ts_perm = np.random.permutation(timesteps)
    n_ts = len(timesteps)
    train_ts = set(ts_perm[:int(n_ts * 0.7)])
    val_ts = set(ts_perm[int(n_ts * 0.7):int(n_ts * 0.85)])
    test_ts = set(ts_perm[int(n_ts * 0.85):])

    # Map samples by timestep
    ts_map = obs_df.groupby('timestep').apply(lambda g: g.index.tolist()).to_dict()

    train_samples = [s for i, s in enumerate(samples)
                     if obs_df.iloc[i // 1]['timestep'] in train_ts]
    # Use indices properly
    sample_indices = obs_df.index.tolist()
    train_idx, val_idx, test_idx = [], [], []
    for si, (_, row) in enumerate(obs_df.iterrows()):
        ts_val = row['timestep']
        if ts_val in train_ts:
            train_idx.append(si)
        elif ts_val in val_ts:
            val_idx.append(si)
        else:
            test_idx.append(si)

    train_samples = [samples[i] for i in train_idx]
    val_samples = [samples[i] for i in val_idx]
    test_samples = [samples[i] for i in test_idx]

    print(f'Train: {len(train_samples)}, Val: {len(val_samples)}, '
          f'Test: {len(test_samples)}')

    # Dataloaders
    train_loader = DataLoader(MatchingDataset(train_samples),
                              batch_size=BATCH_SIZE, shuffle=True,
                              collate_fn=collate_fn, num_workers=0)
    val_loader = DataLoader(MatchingDataset(val_samples),
                            batch_size=BATCH_SIZE, shuffle=False,
                            collate_fn=collate_fn, num_workers=0)
    test_loader = DataLoader(MatchingDataset(test_samples),
                             batch_size=BATCH_SIZE, shuffle=False,
                             collate_fn=collate_fn, num_workers=0)

    # Model
    model = PairwiseMatchingModel(obs_dim=7, tgt_dim=7, hidden=HIDDEN_DIM).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'Model: MLP, hidden={HIDDEN_DIM}, params={n_params:,}')

    opt = AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = CosineAnnealingLR(opt, T_max=NUM_EPOCHS)

    best_val_f1 = 0
    best_state = None

    print(f'\nTraining {NUM_EPOCHS} epochs...')
    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss, train_acc = train_epoch(model, train_loader, opt, DEVICE)
        val_m = evaluate(model, val_loader, DEVICE)
        sched.step()

        if val_m['f1'] > best_val_f1:
            best_val_f1 = val_m['f1']
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch % 5 == 0 or epoch == 1:
            print(f'Epoch {epoch:3d}: Loss={train_loss:.4f} '
                  f'T-Acc={train_acc:.3f} | V-Acc={val_m["accuracy"]:.3f} '
                  f'P={val_m["precision"]:.3f} R={val_m["recall"]:.3f} '
                  f'F1={val_m["f1"]:.3f}')

    # Test
    model.load_state_dict(best_state)
    t0 = time.time()
    test_m = evaluate(model, test_loader, DEVICE)
    elapsed = time.time() - t0

    n_test = len(test_samples)
    avg_ms = (elapsed / n_test) * 1000

    print(f'\n{"="*50}')
    print(f'FINAL TEST RESULTS')
    print(f'{"="*50}')
    print(f'Accuracy:  {test_m["accuracy"]:.4f}')
    print(f'Precision: {test_m["precision"]:.4f}')
    print(f'Recall:    {test_m["recall"]:.4f}')
    print(f'F1-score:  {test_m["f1"]:.4f}')
    print(f'Avg time:  {avg_ms:.2f} ms/obs')

    # Check if targets met
    passed = (test_m['precision'] >= 0.80 and test_m['recall'] >= 0.80)
    print(f'\nTarget (Prec>=0.80, Rec>=0.80): {"PASSED" if passed else "NOT MET"}')

    torch.save({'model_state_dict': best_state, 'test_metrics': test_m},
               os.path.join(DATA_DIR, 'trained_model.pt'))

    with open(os.path.join(DATA_DIR, 'results.txt'), 'w') as f:
        f.write(f'Accuracy:  {test_m["accuracy"]:.4f}\n')
        f.write(f'Precision: {test_m["precision"]:.4f}\n')
        f.write(f'Recall:    {test_m["recall"]:.4f}\n')
        f.write(f'F1-score:  {test_m["f1"]:.4f}\n')
        f.write(f'Avg time:  {avg_ms:.2f} ms/obs\n')


if __name__ == '__main__':
    main()
