"""
Step 1: Download public TLE data from CelesTrak.
Downloads active satellite TLEs (3000+) for the simulation.
"""

import os
import requests

# CelesTrak public API endpoints
# 'active' = currently active satellites (~10,000+ objects)
# 'stations' = space stations (ISS, Tiangong, etc.)
TLE_URLS = {
    'active': 'https://celestrak.org/NORAD/elements/gp.php?GROUP=active&FORMAT=tle',
    'stations': 'https://celestrak.org/NORAD/elements/gp.php?GROUP=stations&FORMAT=tle',
    'starlink': 'https://celestrak.org/NORAD/elements/gp.php?GROUP=starlink&FORMAT=tle',
}

DATA_DIR = 'data'
OUTPUT_FILE = os.path.join(DATA_DIR, 'active_satellites.tle')


def download_tle(url, output_path):
    """Download TLE data from CelesTrak."""
    print(f'Downloading from: {url}')

    try:
        resp = requests.get(url, timeout=60)
        resp.raise_for_status()

        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(resp.text)

        # Count satellites
        lines = resp.text.strip().split('\n')
        n_sats = len([l for l in lines if l.strip().startswith('1 ')])
        print(f'  Downloaded {n_sats} satellites to: {output_path}')
        return n_sats

    except requests.exceptions.RequestException as e:
        print(f'  Download failed: {e}')
        return 0


def main():
    os.makedirs(DATA_DIR, exist_ok=True)

    total = 0
    for name, url in TLE_URLS.items():
        out_path = os.path.join(DATA_DIR, f'{name}.tle')
        n = download_tle(url, out_path)
        total += n

    print(f'\nTotal satellites downloaded: {total}')

    # Also merge all into one file
    merged = []
    for name in TLE_URLS:
        fpath = os.path.join(DATA_DIR, f'{name}.tle')
        if os.path.exists(fpath):
            with open(fpath, 'r', encoding='utf-8') as f:
                merged.append(f.read())

    if merged:
        with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
            f.write('\n'.join(merged))
        print(f'\nMerged TLE saved to: {OUTPUT_FILE}')


if __name__ == '__main__':
    main()
