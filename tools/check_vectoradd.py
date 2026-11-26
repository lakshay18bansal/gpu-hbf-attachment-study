#!/usr/bin/env python3
"""Compare your vectorAdd runs with the shipped ones (the vectorAdd results of the report).

Run first:  models/run_experiments.sh --jobs 4 vectoradd
Then:       python3 tools/check_vectoradd.py            (reads runs/, compares with results/vectoradd/)

Prints, for C1-C4, the cycles, the time relative to C1, the average GPU memory latency and the LHB
hit rate, next to the shipped values. Exit code 0 when every run matches to the cycle.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'models' / 'validate'))
from summarize import summarize  # noqa: E402

MHZ = 1410.0
RUNS = [('C1', 'C1__vectoradd'), ('C2', 'C2__vectoradd'),
        ('C3', 'C3__vectoradd__slots257'), ('C4', 'C4__vectoradd')]


def load(d):
    s = summarize(d)
    h = s.get('hbf') or {}
    hit = 100 * h['lhb_request_hits'] / h['requests'] if h.get('lhb_request_hits') is not None and h.get('requests') else None
    return s['cycles'], s['gpu_mem_latency_avg'] / MHZ, hit


def main():
    mine_dir = Path(os.environ.get('HBF_RUNS', ROOT / 'runs'))
    ship_dir = ROOT / 'results' / 'vectoradd'
    rows, ok = [], True
    for c, name in RUNS:
        try:
            m = load(mine_dir / name)
        except Exception:
            print(f'{c}: no finished run in {mine_dir / name} (run models/run_experiments.sh --jobs 4 vectoradd)')
            ok = False
            continue
        rows.append((c, m, load(ship_dir / name)))
    if not rows:
        sys.exit(1)
    c1m = next((m[0] for c, m, _ in rows if c == 'C1'), None)
    c1s = load(ship_dir / 'C1__vectoradd')[0]
    print(f"{'':4s}{'your cycles':>14s}{'shipped':>12s}{'vs C1':>9s}{'latency':>10s}{'LHB hits':>10s}  match")
    for c, (cy, lat, hit), (scy, _, _) in rows:
        same = cy == scy
        ok &= same
        rel = f'{cy / c1m:.2f}x' if c1m else '-'
        print(f"{c:4s}{cy:>14,}{scy:>12,}{rel:>9s}{lat:>8.2f}us{(f'{hit:.1f}%' if hit is not None else '-'):>10s}  "
              f"{'PASS' if same else 'DIFFERENT'}")
    print(f"\nreport: C2 {3377812 / c1s:.2f}x, C3 {3302327 / c1s:.2f}x, C4 {120403 / c1s:.2f}x of C1; "
          'latency 0.37 / 19.57 / 19.29 / 0.48 us; C4 LHB hits 97.8%')
    print('ALL MATCH' if ok else 'NOT ALL MATCH')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
