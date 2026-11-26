#!/usr/bin/env python3
"""Projected full-token time of C3 with 257 flash request slots per partition.

The full C3 run with 257 slots takes about a day, so the study projects it from one decoder layer
(all 28 decoder layers run the same kernels on weights of the same size):

    C3_257 full = C2 full x (C3_257 layer / C2 layer)

The same projection is checked on two designs that do have a full run (C4, and C3 with its
default large slot pool); it is within 1% of the real full-token time.

usage: python3 tools/project_c3_full.py [--dir results]     (or --dir runs for your own runs)
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'models' / 'validate'))
from summarize import summarize  # noqa: E402

MHZ = 1410.0


def cycles(base, group, run):
    # results/ keeps runs in group folders; runs/ (your own runs) is flat
    for d in (base / group / run, base / run):
        if d.exists():
            return summarize(d)['cycles']
    sys.exit(f'missing run {run} in {base}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default=str(ROOT / 'results'), help='results/ (default) or your runs/ folder')
    base = Path(ap.parse_args().dir)
    F, L = 'qwen3_full', 'qwen3_layer13'
    c1 = cycles(base, F, 'C1__qwen3_full')
    c2f, c2l = cycles(base, F, 'C2__qwen3_full'), cycles(base, L, 'C2__qwen3_layer13')

    print('Check of the projection on runs that exist in full:')
    for name, full, layer in [('C4 (16 MiB LHB)', 'C4__qwen3_full', 'C4__qwen3_layer13'),
                              ('C3 (default slot pool)', 'C3__qwen3_full', 'C3__qwen3_layer13')]:
        real = cycles(base, F, full)
        proj = c2f * cycles(base, L, layer) / c2l
        print(f'  {name:24s} real {real / MHZ / 1000:8.2f} ms   projected {proj / MHZ / 1000:8.2f} ms'
              f'   error {100 * (proj - real) / real:+.2f}%')

    proj = c2f * cycles(base, L, 'C3__qwen3_layer13__slots257') / c2l
    print(f'\nC3 with 257 slots, full token (projected): {proj / MHZ / 1000:.2f} ms/token, '
          f'{proj / c1:.2f}x C1 ({round(proj):,} cycles)')


if __name__ == '__main__':
    main()
