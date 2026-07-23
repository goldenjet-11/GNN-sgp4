"""
Step 3: Build observation-target bipartite graphs for GNN matching.

Per timestep graph:
- Observation nodes (n_obs ≈ 200-400)
- Target nodes: only those that are candidates for ≥1 observation (~200-500)
- Edges: obs_node -> candidate target nodes (bidirectional)
- Labels: true target_id for each observation (mapped to local index)
"""

import os
import numpy as np
import pandas as pd
import torch
from collections import defaultdict
from tqdm import tqdm

from utils import load_tle, propagate_position, eci_to_radec

K_CANDIDATES = 50
DATA_DIR = 'data'
OUTPUT_DIR = os.path.join(DATA_DIR, 'graphs')


def angular_separation(ra1, dec1, ra2, dec2):
    d_ra = np.radians(ra1 - ra2)
    d_dec = np.radians(dec1 - dec2)
    a = np.sin(d_dec / 2) ** 2 + np.cos(np.radians(dec1)) * \
        np.cos(np.radians(dec2)) * np.sin(d_ra / 2) ** 2
    return np.degrees(2 * np.arcsin(np.sqrt(np.clip(a, 0, 1))))


def build_graph_for_timestep(obs_group, target_sats, target_radec, n_targets_global):
    """Build one graph for a single timestep.

    Only includes target nodes that are candidates (top-K) for >=1 observation.
    """
    n_obs = len(obs_group)

    # For each observation, find top-K target candidates
    obs_candidates = []  # List of (global_tid, ang_dist) lists
    all_candidate_tids = set()

    for _, row in obs_group.iterrows():
        obs_ra = row['ra_obs']
        obs_dec = row['dec_obs']

        # Compute angular distances to all targets
        dists = []
        for tid, (tgt_ra, tgt_dec) in target_radec.items():
            ang_dist = angular_separation(obs_ra, obs_dec, tgt_ra, tgt_dec)
            dists.append((tid, ang_dist))

        dists.sort(key=lambda x: x[1])
        top_k = dists[:K_CANDIDATES]

        obs_candidates.append(top_k)
        for tid, _ in top_k:
            all_candidate_tids.add(tid)

    # Ensure true targets are always included
    for i, (_, row) in enumerate(obs_group.iterrows()):
        true_tid = int(row['target_id'])
        if true_tid not in all_candidate_tids:
            all_candidate_tids.add(true_tid)

    # Map global target IDs to local indices
    local_tids = sorted(all_candidate_tids)
    global_to_local = {gt: lt for lt, gt in enumerate(local_tids)}
    n_targets_local = len(local_tids)

    # Build node features
    # Observation nodes: [ra_norm, dec_norm, sin(ra), cos(ra), sin(dec), cos(dec), 0]
    obs_features = np.zeros((n_obs, 7), dtype=np.float32)
    y_labels = np.zeros(n_obs, dtype=np.int64)

    for i, (_, row) in enumerate(obs_group.iterrows()):
        ra = row['ra_obs']
        dec = row['dec_obs']
        obs_features[i] = [
            ra / 360.0,
            (dec + 90.0) / 180.0,
            np.sin(np.radians(ra)),
            np.cos(np.radians(ra)),
            np.sin(np.radians(dec)),
            np.cos(np.radians(dec)),
            0.0,
        ]
        y_labels[i] = global_to_local[int(row['target_id'])]

    # Target nodes: [ra_norm, dec_norm, sin, cos, sin, cos, 1]
    tgt_features = np.zeros((n_targets_local, 7), dtype=np.float32)
    for lt, gt in enumerate(local_tids):
        tgt_ra, tgt_dec = target_radec[gt]
        tgt_features[lt] = [
            tgt_ra / 360.0,
            (tgt_dec + 90.0) / 180.0,
            np.sin(np.radians(tgt_ra)),
            np.cos(np.radians(tgt_ra)),
            np.sin(np.radians(tgt_dec)),
            np.cos(np.radians(tgt_dec)),
            1.0,
        ]

    # Concatenate: obs nodes first, then target nodes
    node_features = np.concatenate([obs_features, tgt_features], axis=0)

    # Build edges: observation -> candidate targets (bidirectional)
    edge_list = []
    edge_attrs = []

    for obs_idx, candidates in enumerate(obs_candidates):
        # Ensure true target has an edge
        true_tid = int(obs_group.iloc[obs_idx]['target_id'])
        has_true = any(gt == true_tid for gt, _ in candidates)

        for rank, (gt, ang_dist) in enumerate(candidates):
            if gt in global_to_local:
                lt = global_to_local[gt]
                tgt_node_idx = n_obs + lt

                # Bidirectional
                edge_list.append([obs_idx, tgt_node_idx])
                edge_list.append([tgt_node_idx, obs_idx])

                # Edge features
                hist_prob = 1.0 / (rank + 1)
                norm_ang = np.clip(ang_dist / 5.0, 0, 1.0)
                ef = np.array([ang_dist, norm_ang, hist_prob], dtype=np.float32)
                edge_attrs.append(ef)
                edge_attrs.append(ef)

        # Force true target edge if not in top-K
        if not has_true and true_tid in global_to_local:
            lt = global_to_local[true_tid]
            tgt_node_idx = n_obs + lt
            tgt_ra, tgt_dec = target_radec[true_tid]
            true_ang_dist = angular_separation(obs_group.iloc[obs_idx]['ra_obs'],
                                                obs_group.iloc[obs_idx]['dec_obs'],
                                                tgt_ra, tgt_dec)
            edge_list.append([obs_idx, tgt_node_idx])
            edge_list.append([tgt_node_idx, obs_idx])
            ef = np.array([true_ang_dist, np.clip(true_ang_dist / 5.0, 0, 1.0), 1.0],
                          dtype=np.float32)
            edge_attrs.append(ef)
            edge_attrs.append(ef)

    if len(edge_list) == 0:
        return None

    edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
    edge_attr = torch.tensor(np.array(edge_attrs, dtype=np.float32))
    x = torch.tensor(node_features)
    y = torch.tensor(y_labels, dtype=torch.long)

    return {
        'x': x,
        'edge_index': edge_index,
        'edge_attr': edge_attr,
        'y': y,
        'n_obs': n_obs,
        'n_targets': n_targets_local,
        'local_to_global': local_tids,
    }


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print('Loading data...')
    obs_df = pd.read_csv(os.path.join(DATA_DIR, 'observations.csv'))
    target_df = pd.read_csv(os.path.join(DATA_DIR, 'targets.csv'))

    tle_file = os.path.join(DATA_DIR, 'active_satellites.tle')
    if not os.path.exists(tle_file):
        tle_file = os.path.join(DATA_DIR, 'active.tle')

    all_sats = load_tle(tle_file)
    norad_to_sat = {sat['norad_id']: sat for sat in all_sats}

    target_sats = []
    for _, row in target_df.iterrows():
        norad_id = row['norad_id']
        target_sats.append(norad_to_sat.get(norad_id))

    # Filter observations with valid target
    valid_tids = {i for i, s in enumerate(target_sats) if s is not None}
    obs_df = obs_df[obs_df['target_id'].isin(valid_tids)].copy()

    n_targets_global = len(target_sats)
    print(f'Targets: {n_targets_global}, Observations: {len(obs_df)}')

    # Group by timestep
    obs_df['time_dt'] = pd.to_datetime(obs_df['time_utc'])

    print(f'\nBuilding graphs...')
    all_graphs = []

    for ts, group in tqdm(obs_df.groupby('timestep'), desc='Timesteps'):
        if len(group) < 10:
            continue

        time_dt = group['time_dt'].iloc[0].to_pydatetime()

        # Propagate all targets
        target_radec = {}
        for tid, sat in enumerate(target_sats):
            if sat is None:
                continue
            pos = propagate_position(sat['satrec'], time_dt)
            if pos is not None:
                ra, dec = eci_to_radec(pos)
                target_radec[tid] = (ra, dec)

        graph = build_graph_for_timestep(group, target_sats, target_radec,
                                          n_targets_global)
        if graph is not None and graph['n_obs'] > 0:
            all_graphs.append(graph)

    print(f'  Built {len(all_graphs)} graphs')

    # Stats
    n_obs_per_graph = [g['n_obs'] for g in all_graphs]
    n_tgt_per_graph = [g['n_targets'] for g in all_graphs]
    print(f'  Obs/graph: mean={np.mean(n_obs_per_graph):.0f}, '
          f'min={np.min(n_obs_per_graph)}, max={np.max(n_obs_per_graph)}')
    print(f'  Targets/graph: mean={np.mean(n_tgt_per_graph):.0f}, '
          f'min={np.min(n_tgt_per_graph)}, max={np.max(n_tgt_per_graph)}')

    # Split
    n_total = len(all_graphs)
    n_train = int(n_total * 0.7)
    n_val = int(n_total * 0.15)

    indices = np.random.RandomState(42).permutation(n_total)
    splits = {
        'train': [all_graphs[i] for i in indices[:n_train]],
        'val': [all_graphs[i] for i in indices[n_train:n_train + n_val]],
        'test': [all_graphs[i] for i in indices[n_train + n_val:]],
    }

    for split_name, graphs in splits.items():
        filepath = os.path.join(OUTPUT_DIR, f'{split_name}_graphs.pt')
        torch.save(graphs, filepath)
        n_obs_total = sum(g['n_obs'] for g in graphs)
        print(f'  {split_name}: {len(graphs)} graphs, {n_obs_total} obs')

    torch.save({'n_targets_global': n_targets_global},
               os.path.join(OUTPUT_DIR, 'metadata.pt'))
    print(f'\nSaved to {OUTPUT_DIR}/')


if __name__ == '__main__':
    main()
