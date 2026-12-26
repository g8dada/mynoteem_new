"""Markdown result tables for REPORT.md: seed mean ± sd, paired-bootstrap Δ vs A0 and vs 261211 SOL_match."""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import lib as L  # noqa: E402

R = os.path.join(L.OUT, 'runs')
SOL = '/data/hakka/mynoteem_new/runs/261211_exp/train/SOL_match/seed*/notes.json'
ALIAS = json.load(open(os.path.join(L.OUT, 'summary', 'aliases.json')))
stems = sorted(L.split_stems('test'))
held = [s for s in stems if int(s[-2:]) >= 6]
dev = [s for s in stems if int(s[-2:]) <= 5]


def load(n):
    n = ALIAS.get(n, n)
    return [json.load(open(f))['counts'] for f in sorted(glob.glob(os.path.join(R, n, 'seed*', 'result.json')))]


sol = [L.counts({s: json.load(open(f))['ES'][s] for s in stems}) for f in sorted(glob.glob(SOL))]
a0 = load('A0')


def m(cs, ss, k):
    v = [L.pool(c, ss)[k] * (100 if 'F1' in k else 1) for c in cs]
    return np.mean(v), np.std(v)


def d(cs, ref, ss, k):
    b = L.boot_diff(cs, ref, ss, k)
    star = ' *' if b['lo'] > 0 or b['hi'] < 0 else ''
    return f"{b['diff'] * 100:+.1f} [{b['lo'] * 100:+.1f}, {b['hi'] * 100:+.1f}]{star}"


def table(names, desc):
    print('| ID | what | dev score | COn all20 | COnP all20 | COn v6–20 | COnP v6–20 | notes/GT | ΔCOn vs A0 (all20) | ΔCOnP vs A0 (all20) | ΔCOn vs SOL_match | ΔCOnP vs SOL_match |')
    print('|---|---|---|---|---|---|---|---|---|---|---|---|')
    for n in names:
        cs = load(n)
        if not cs:
            continue
        ds = (m(cs, dev, 'COn_F1')[0] + m(cs, dev, 'COnP_F1')[0]) / 2
        row = [n + (f' (= {ALIAS[n]})' if n in ALIAS else ''), desc.get(n, ''), f'{ds:.1f}']
        for ss in (stems, held):
            for k in ('COn_F1', 'COnP_F1'):
                mu, sd = m(cs, ss, k)
                row.append(f'{mu:.1f} ± {sd:.1f}' if len(cs) > 1 else f'{mu:.1f}')
        row.append(f"{m(cs, stems, 'count_ratio')[0]:.2f}")
        row += ['—', '—'] if n == 'A0' else [d(cs, a0, stems, 'COn_F1'), d(cs, a0, stems, 'COnP_F1')]
        row += [d(cs, sol, stems, 'COn_F1'), d(cs, sol, stems, 'COnP_F1')]
        print('| ' + ' | '.join(row) + ' |')
    print()


DESC = {'A0': 'pretrained, no refiner', 'A1-N': 'conv only', 'A1-NO': 'conv only', 'A2-N': 'time attn', 'A2-NO': 'time attn',
        'A3-N': 'pitch attn', 'A3-NO': 'pitch attn', 'A4-N': 'axial attn', 'A4-NO': 'axial attn',
        'A5a': 'A4-NO, 1 layer', 'A5b': 'A4-NO, 4 layers',
        'B1': 'DTW', 'B2': 'hist', 'B3': 'count', 'B4': 'DTW+hist', 'B5': 'DTW+NV', 'B6': 'DTW+hist+NV', 'B7': 'B6+mono',
        'B-best-NO': 'best B in mode NO', 'C2': '±5 pitch-shift aug', 'C1': 'no aug'}
if __name__ == '__main__':
    for st, names in (('A', ['A0', 'A1-N', 'A1-NO', 'A2-N', 'A2-NO', 'A3-N', 'A3-NO', 'A4-N', 'A4-NO', 'A5a', 'A5b']),
                      ('B', ['A0', 'B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B-best-NO']),
                      ('C', ['A0', 'C2', 'C1'])):
        print(f'### Stage {st}\n'); table(names, DESC)
    sm = [L.pool(c, stems) for c in sol]
    print(f"SOL_match rescored: all20 COn {np.mean([x['COn_F1'] for x in sm]) * 100:.1f} COnP {np.mean([x['COnP_F1'] for x in sm]) * 100:.1f} ratio {np.mean([x['count_ratio'] for x in sm]):.2f}")
