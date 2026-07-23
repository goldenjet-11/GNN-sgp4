"""
Utility functions for the GNN Space Target Matching Project.
"""

import numpy as np
from datetime import datetime, timedelta
from sgp4.api import Satrec, jday


def load_tle(filepath):
    """Load TLE data from a 3-line format file.
    Returns list of dicts: {name, satrec, tle_line1, tle_line2}
    """
    satellites = []
    with open(filepath, 'r', encoding='utf-8') as f:
        lines = [l.strip() for l in f.readlines() if l.strip()]

    i = 0
    while i + 2 < len(lines):
        name = lines[i]
        line1 = lines[i + 1]
        line2 = lines[i + 2]

        # Check if this looks like TLE (line1 starts with '1 ')
        if line1.startswith('1 ') and line2.startswith('2 '):
            try:
                satrec = Satrec.twoline2rv(line1, line2)
                satellites.append({
                    'name': name,
                    'satrec': satrec,
                    'norad_id': int(line1[2:7].strip()),
                    'tle_line1': line1,
                    'tle_line2': line2,
                })
                i += 3
            except Exception:
                i += 1
        else:
            i += 1

    return satellites


def propagate_position(sat, dt_utc):
    """Propagate a satellite position to a given UTC datetime.
    Returns (x, y, z) in km (TEME frame), or None if error.
    """
    jd, fr = jday(dt_utc.year, dt_utc.month, dt_utc.day,
                  dt_utc.hour, dt_utc.minute, dt_utc.second)
    error, r, v = sat.sgp4(jd, fr)
    if error != 0:
        return None
    return np.array(r)  # (x, y, z) in km


def eci_to_radec(pos_eci, observer_eci=None):
    """Convert ECI position to RA/Dec (degrees).
    If observer_eci is provided, computes relative position.
    """
    if observer_eci is not None:
        pos_eci = pos_eci - observer_eci

    x, y, z = pos_eci
    ra = np.degrees(np.arctan2(y, x)) % 360.0
    dec = np.degrees(np.arctan2(z, np.sqrt(x ** 2 + y ** 2)))
    return ra, dec


def mahalanobis_distance(x, y, cov_inv=None):
    """Compute Mahalanobis distance between two vectors."""
    delta = np.array(x) - np.array(y)
    if cov_inv is not None:
        return np.sqrt(delta @ cov_inv @ delta)
    else:
        return np.sqrt(np.sum(delta ** 2))


def compute_metrics(y_true, y_pred):
    """Compute Precision, Recall, F1-score.
    y_true: ground truth target indices (N,)
    y_pred: predicted target indices (N,)
    """
    from sklearn.metrics import precision_score, recall_score, f1_score

    # For multi-class matching: correct = predicted matches true
    correct = (y_true == y_pred)

    precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)

    accuracy = np.mean(correct)

    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'total': len(y_true),
        'correct': int(np.sum(correct)),
    }
