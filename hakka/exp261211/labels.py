"""Build E-step label files for training: runs/261211_exp/labels/<name>.json
{stem: {notes:[(on,off,pitch)], rel:[...], keep:[bool], matched:[bool]?, pitch_ok:[bool]?, f0_pitch:[...]?}}
for all training + validation verses AND the 20 test verses (test labels are only scored, never trained on).

A label config = DTW cost (estep2.cost_matrix keys) + optional SOLEA refinement + mask rule:
  mask 'flex'  : drop the 30 % least reliable notes by FlexDTW agreement (tau = 30 % quantile over TRAIN)
  mask 'match' : drop the 30 % with the lowest SOLEA local match ratio
  mask 'chunk' : keep only runs of matched notes spanning >= 2.5 s (paper's SOLEA rule)
  mask 'none'
Usage: python labels.py N0 [more names]       (configs in LABEL_CFGS or runs/261211_exp/labels/extra_label_cfgs.json)
       python labels.py --pitch NAME          (add pitch_ok / f0_pitch from pyin+crepe+pesto, Exp 4c)
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import estep2 as E  # noqa: E402
import lib as L  # noqa: E402
import reliability as R  # noqa: E402

C = L.C
OUT = os.path.join(L.EXP, 'labels')
BASE = dict(feat='Yn', domain='chroma', alpha=0.25, gamma=0.0, maps=None, refine=None, mask='flex',
            flex_L=200, flex_eps=17, drop=0.30)
LABEL_CFGS = {'N0': {}}


def cfg_of(name):
    extra_p = os.path.join(OUT, 'extra_label_cfgs.json')
    extra = json.load(open(extra_p)) if os.path.isfile(extra_p) else {}
    d = dict(BASE); d.update(LABEL_CFGS.get(name, extra.get(name, {})))
    return d


def one(args):
    stem, cfg = args
    if cfg.get('alpha_per_verse') is not None:
        cfg = dict(cfg, alpha=cfg['alpha_per_verse'].get(stem, cfg['alpha']))
    if cfg.get('alpha_t_model') is not None:
        import exp2_alpha as A2
        cfg = dict(cfg, alpha_t=A2.alpha_t_for(stem, cfg['alpha_t_model'], cfg.get('maps')))
    r = E.align(stem, cfg)
    notes = r['notes']
    rel_flex = R.per_note(r['score_frames'], r['path'],
                          R.path_reliability(r['C'], r['path'], L=cfg['flex_L'], eps=cfg['flex_eps']))
    out = {'notes': [list(map(float, n)) for n in notes], 'rel_flex': rel_flex.tolist()}
    if cfg['refine']:
        rf = cfg['refine']
        ev = E.detect_events(stem, rf['det'])
        notes, matched = E.refine(notes, r['score_frames'], ev, rf['eps'], rf['label'], rf['iters'])
        out['notes'] = [list(map(float, n)) for n in notes]
        out['matched'] = matched.tolist()
        out['rel_match'] = E.match_reliability(notes, matched).tolist()
        out['chunk_keep'] = E.chunk_keep(notes, matched).tolist()
    elif cfg['mask'] in ('match', 'chunk'):
        raise ValueError('match/chunk masks need a refine config')
    return stem, out


def build(name, workers=14, stems=None):
    cfg = cfg_of(name)
    stems = stems or (L.TRAIN + L.VAL + L.GT)
    with Pool(workers) as p:
        res = dict(p.map(one, [(s, cfg) for s in stems]))
    if cfg['mask'] == 'flex' or cfg['mask'] == 'match':
        key = 'rel_flex' if cfg['mask'] == 'flex' else 'rel_match'
        tau = float(np.quantile(np.concatenate([res[s][key] for s in L.TRAIN if s in res]), cfg['drop']))
        for s in res:
            res[s]['rel'] = res[s][key]
            res[s]['keep'] = [bool(r >= tau) for r in res[s][key]]
    elif cfg['mask'] == 'chunk':
        for s in res:
            res[s]['rel'] = res[s]['rel_match']; res[s]['keep'] = res[s]['chunk_keep']
    else:
        for s in res:
            res[s]['rel'] = res[s]['rel_flex']; res[s]['keep'] = [True] * len(res[s]['notes'])
    res['_cfg'] = {k: v for k, v in cfg.items() if k not in ('alpha_per_verse',)}
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, f'{name}.json'), 'w'))
    print(name, 'labels for', len(res) - 1, 'verses', flush=True)
    return res


def _pitch_one(args):
    stem, notes = args
    modes = E.note_f0_modes(stem, notes)
    ok, f0p = [], []
    for (_, _, p), m in zip(notes, modes):
        v = [x for x in m.values() if x is not None]
        ok.append(sum(x == p for x in v) >= 2)                     # majority of the 3 extractors agree with the label
        cons = v[0] if len(v) == 3 and len(set(v)) == 1 else None  # all 3 voiced and identical
        f0p.append(cons)
    return stem, ok, f0p, modes


def add_pitch(name, workers=14):
    p = os.path.join(OUT, f'{name}.json')
    lab = json.load(open(p))
    stems = [s for s in lab if not s.startswith('_')]
    with Pool(workers) as pool:
        out = pool.map(_pitch_one, [(s, [tuple(n) for n in lab[s]['notes']]) for s in stems])
    for s, ok, f0p, modes in out:
        lab[s]['pitch_ok'] = ok; lab[s]['f0_pitch'] = f0p; lab[s]['f0_modes'] = modes
    json.dump(lab, open(p, 'w'))
    tr = [x for s, x, _, _ in out if s in L.TRAIN]
    print(name, 'pitch_ok fraction on TRAIN notes:', float(np.mean(np.concatenate(tr))))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('names', nargs='+')
    ap.add_argument('--pitch', action='store_true')
    a = ap.parse_args()
    for n in a.names:
        add_pitch(n) if a.pitch else build(n)
