"""
Step 2: Simulate star sensor observations from TLE data.

Simulation design:
- 3000 target satellites with real TLE orbits
- 50 observer satellites at various orbits
- At each timestep, each observer points at a random sky region,
  and "observes" the K closest targets (simulating a star sensor's FOV)
- Add 2 arcsec Gaussian noise to RA/Dec
- Some observations are randomly dropped (detection prob = 0.9)
- Result: realistic spatial distribution + guaranteed data coverage
"""

import os
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from tqdm import tqdm

from utils import load_tle, propagate_position, eci_to_radec


def angular_separation(ra1, dec1, ra2, dec2):
    """Angular separation in degrees."""
    d_ra = np.radians(ra1 - ra2)
    d_dec = np.radians(dec1 - dec2)
    a = np.sin(d_dec / 2) ** 2 + np.cos(np.radians(dec1)) * \
        np.cos(np.radians(dec2)) * np.sin(d_ra / 2) ** 2
    return np.degrees(2 * np.arcsin(np.sqrt(np.clip(a, 0, 1))))


def main():
    # ── Config ─────────────────────────────────────────────────────────────
    N_TARGETS = 3000
    N_OBSERVERS = 30
    N_TIMESTEPS = 100
    TIMESTEP_SEC = 120           # 2 min between obs
    OBS_PER_SENSOR = 15          # Targets per sensor per frame
    DETECT_PROB = 0.90
    NOISE_ARCSEC = 2.0
    NOISE_STD_DEG = NOISE_ARCSEC / 3600.0
    START_TIME = datetime(2025, 6, 1, 0, 0, 0)
    DATA_DIR = 'data'
    SEED = 42

    np.random.seed(SEED)
    os.makedirs(DATA_DIR, exist_ok=True)

    # ── Load TLE ────────────────────────────────────────────────────────────
    tle_file = os.path.join(DATA_DIR, 'active_satellites.tle')
    if not os.path.exists(tle_file):
        tle_file = os.path.join(DATA_DIR, 'active.tle')

    print(f'Loading TLE: {tle_file}')
    all_sats = load_tle(tle_file)
    print(f'  Total satellites: {len(all_sats)}')

    assert len(all_sats) >= N_TARGETS + N_OBSERVERS, \
        f'Need {N_TARGETS + N_OBSERVERS} sats, got {len(all_sats)}'

    idx = np.random.permutation(len(all_sats))
    target_sats = [all_sats[i] for i in idx[:N_TARGETS]]
    observer_sats = [all_sats[i] for i in idx[N_TARGETS:N_TARGETS + N_OBSERVERS]]

    print(f'  Targets: {N_TARGETS}, Observers: {N_OBSERVERS}')

    # ── Save catalog ────────────────────────────────────────────────────────
    pd.DataFrame([{
        'target_id': i, 'name': s['name'], 'norad_id': s['norad_id'],
        'tle_line1': s['tle_line1'], 'tle_line2': s['tle_line2'],
    } for i, s in enumerate(target_sats)]).to_csv(
        os.path.join(DATA_DIR, 'targets.csv'), index=False)

    pd.DataFrame([{
        'observer_id': i, 'name': s['name'], 'norad_id': s['norad_id'],
    } for i, s in enumerate(observer_sats)]).to_csv(
        os.path.join(DATA_DIR, 'observers.csv'), index=False)

    # ── Simulate ────────────────────────────────────────────────────────────
    print(f'\nSimulating: {N_TIMESTEPS} steps x {N_OBSERVERS} observers '
          f'x ~{OBS_PER_SENSOR} targets')
    print(f'  Noise: {NOISE_ARCSEC} arcsec')
    print(f'  Expected total obs: ~{N_TIMESTEPS * N_OBSERVERS * OBS_PER_SENSOR * DETECT_PROB:.0f}')

    observations = []
    obs_id_counter = 0
    target_obs_count = np.zeros(N_TARGETS, dtype=int)

    for ts in tqdm(range(N_TIMESTEPS), desc='Simulating'):
        t_utc = START_TIME + timedelta(seconds=ts * TIMESTEP_SEC)

        # Propagate all targets
        target_radec = {}
        for tid, sat in enumerate(target_sats):
            pos = propagate_position(sat['satrec'], t_utc)
            if pos is not None:
                ra, dec = eci_to_radec(pos)
                target_radec[tid] = (ra, dec)

        # Propagate observers
        observer_radec = {}
        for oid, sat in enumerate(observer_sats):
            pos = propagate_position(sat['satrec'], t_utc)
            if pos is not None:
                ra, dec = eci_to_radec(pos)
                observer_radec[oid] = (ra, dec)

        # Each observer observes closest targets
        for oid, (obs_ra, obs_dec) in observer_radec.items():
            # Compute angular distances to all targets
            distances = []
            for tid, (tgt_ra, tgt_dec) in target_radec.items():
                sep = angular_separation(obs_ra, obs_dec, tgt_ra, tgt_dec)
                distances.append((tid, sep, tgt_ra, tgt_dec))

            # Sort by distance, take top K*2 then randomly subsample
            # (adding diversity to the training data)
            distances.sort(key=lambda x: x[1])
            candidates = distances[:OBS_PER_SENSOR * 3]  # bigger pool

            # Randomly select from candidates to add variety
            if len(candidates) > OBS_PER_SENSOR:
                selected_idx = np.random.choice(
                    len(candidates), OBS_PER_SENSOR, replace=False)
                selected = [candidates[i] for i in selected_idx]
            else:
                selected = candidates

            for tid, sep, tgt_ra, tgt_dec in selected:
                if np.random.random() > DETECT_PROB:
                    continue

                # Add Gaussian noise
                obs_ra_noisy = tgt_ra + np.random.normal(0, NOISE_STD_DEG)
                obs_dec_noisy = tgt_dec + np.random.normal(0, NOISE_STD_DEG)

                observations.append({
                    'obs_id': obs_id_counter,
                    'timestep': ts,
                    'time_utc': t_utc.isoformat(),
                    'observer_id': oid,
                    'target_id': tid,
                    'ra_obs': obs_ra_noisy,
                    'dec_obs': obs_dec_noisy,
                    'ra_true': tgt_ra,
                    'dec_true': tgt_dec,
                    'angular_sep_deg': sep,
                })
                obs_id_counter += 1
                target_obs_count[tid] += 1

    obs_df = pd.DataFrame(observations)
    obs_df.to_csv(os.path.join(DATA_DIR, 'observations.csv'), index=False)

    # ── Stats ───────────────────────────────────────────────────────────────
    print(f'\n--- Results ---')
    print(f'Total observations: {len(obs_df)}')
    print(f'Unique targets observed: {(target_obs_count > 0).sum()}/{N_TARGETS}')
    print(f'Obs per target: mean={target_obs_count.mean():.1f}, '
          f'min={target_obs_count.min()}, max={target_obs_count.max()}')
    print(f'Avg obs/timestep: {len(obs_df) / N_TIMESTEPS:.1f}')

    # Coverage histogram
    bins = [0, 1, 3, 5, 10, 20, 50, 1000]
    for lo, hi in zip(bins[:-1], bins[1:]):
        n = ((target_obs_count >= lo) & (target_obs_count < hi)).sum()
        print(f'  Targets with {lo:3d}-{hi:3d} obs: {n}')

    if (target_obs_count > 0).sum() < N_TARGETS:
        print(f'\nWARNING: {N_TARGETS - (target_obs_count > 0).sum()} '
              f'targets have zero observations!')
        print('Training will use only targets with observations.')

    print(f'\nData saved to {DATA_DIR}/')


if __name__ == '__main__':
    main()
