"""After Stage A: select winners on v1-5 (seed mean of (COn F1 + COnP F1)/2) and run A5 -> B -> C.
Writes runs/261221_attention/summary/aliases.json (B1 = Stage A mode-N winner, C2 = Stage B winner) and selection.json.
python hakka/exp261221/pipeline.py
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lib as L  # noqa: E402
import run_stage as R  # noqa: E402

SUM = os.path.join(L.OUT, 'summary')


def cfg_of(name):
    r = json.load(open(glob.glob(os.path.join(L.OUT, 'runs', name, 'seed*', 'result.json'))[0]))['args']
    return dict(arch=r['arch'], mode=r['mode'], layers=r['layers'], losses=','.join(r['losses']), no_aug=r['no_aug'])


def dev(name):
    rs = [json.load(open(f)) for f in glob.glob(os.path.join(L.OUT, 'runs', name, 'seed*', 'result.json'))]
    assert len(rs) == 3, f'{name}: {len(rs)} finished seeds'
    return float(np.mean([(r['dev']['COn_F1'] + r['dev']['COnP_F1']) / 2 for r in rs]))


def best(names):
    sc = {n: dev(n) for n in names}
    return max(sc, key=sc.get), sc


def main():
    os.makedirs(SUM, exist_ok=True)
    sel, alias = {}, {}
    A = [f'{a}-{m}' for a in ('A1', 'A2', 'A3', 'A4') for m in ('N', 'NO')]
    # A5: depth on the best ATTENTION config (A2-A4, any mode)
    wa, sc = best([n for n in A if not n.startswith('A1')])
    sel['A_attention_winner'] = dict(name=wa, scores=sc)
    c = cfg_of(wa)
    alias['A5a_desc'] = f"{wa}, 1 layer"; alias['A5b_desc'] = f"{wa}, 4 layers"
    if os.environ.get('SKIP_A5'):      # A5 launched separately (it is mode NO here, so it cannot change B's base)
        assert c['mode'] == 'NO'
        candN = [n for n in A if n.endswith('-N')]
    else:
        R.run([dict(name='A5a', **{**c, 'layers': 1}), dict(name='A5b', **{**c, 'layers': 4})])
        # B: arch/layers of the best MODE-N config of Stage A (incl. A5 if it is mode N)
        candN = [n for n in A if n.endswith('-N')] + [n for n in ('A5a', 'A5b') if cfg_of(n)['mode'] == 'N']
    wn, sc = best(candN)
    sel['A_modeN_winner'] = dict(name=wn, scores=sc)
    alias['B1'] = wn
    json.dump(alias, open(os.path.join(SUM, 'aliases.json'), 'w'), indent=1, ensure_ascii=False)
    c = cfg_of(wn)
    LOSS = {'B2': 'hist', 'B3': 'count', 'B4': 'dtw,hist', 'B5': 'dtw,nv', 'B6': 'dtw,hist,nv', 'B7': 'dtw,hist,nv,mono'}
    R.run([dict(name=k, **{**c, 'losses': v}) for k, v in LOSS.items()])
    wb, sc = best(['B1'.replace('B1', wn)] + list(LOSS))
    sel['B_winner'] = dict(name=wb, scores=sc)
    cb = cfg_of(wb)
    R.run([dict(name='B-best-NO', **{**cb, 'mode': 'NO'})])
    wb2, sc = best([wb, 'B-best-NO'])
    sel['B_winner_incl_NO'] = dict(name=wb2, scores=sc)
    alias['C2'] = wb2
    json.dump(alias, open(os.path.join(SUM, 'aliases.json'), 'w'), indent=1, ensure_ascii=False)
    R.run([dict(name='C1', **{**cfg_of(wb2), 'no_aug': True})])
    json.dump(sel, open(os.path.join(SUM, 'selection.json'), 'w'), indent=1, ensure_ascii=False)
    print('PIPELINE DONE', json.dumps(sel, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
