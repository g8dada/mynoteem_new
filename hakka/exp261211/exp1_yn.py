"""Exp 1 — enhancing Yn (the note posteriorgram) for the DTW E-step. Label screen only, no training.
-> runs/261211_exp/exp1_yn/

Every variant keeps the rest of the frozen E-step (exact frame times, sung octave, no snapping); only the
audio pitch feature / cost changes. Each is run with alpha = .25 (f0 mixed in, current recipe) and alpha = 0
(Yn-type feature alone, shows the feature's own quality).
  N0  Yn chroma (current)                    N1  Yp (contour) folded to semitones
  N1x sqrt(Yn * Yp)                          N2  f0-gated Yn (Gaussian around pyin f0, voicing-weighted)
  N3  pitch domain (88 keys vs sung-octave score) instead of chroma
  N4  + onset cost γ·C_onset (DLNCO-like, Yo vs score-onset impulses), γ ∈ {.1,.25,.5}
  N5  sharpened Yn (Yn², 5-frame median)     N7  Yn from the trained B0 model (seed 0, ES checkpoint)
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import estep2 as E  # noqa: E402
import lib as L  # noqa: E402
import screen as S  # noqa: E402

C = L.C
OUT = os.path.join(L.EXP, 'exp1_yn')
B = dict(feat='Yn', domain='chroma', alpha=0.25, gamma=0.0, maps=None)
VARIANTS = {
    'N0 Yn (α=.25)': {},
    'N0 Yn (α=0)': dict(alpha=0.0),
    'N1 Yp (α=.25)': dict(feat='Yp'),
    'N1 Yp (α=0)': dict(feat='Yp', alpha=0.0),
    'N1x √(Yn·Yp) (α=.25)': dict(feat='YnYp'),
    'N2 f0-gated Yn (α=.25)': dict(feat='Yn_gate'),
    'N2 f0-gated Yn (α=0)': dict(feat='Yn_gate', alpha=0.0),
    'N3 pitch-domain Yn (α=.25)': dict(domain='pitch'),
    'N3 pitch-domain Yn (α=0)': dict(domain='pitch', alpha=0.0),
    'N4 +onset γ=.1 (α=.25)': dict(gamma=0.1),
    'N4 +onset γ=.25 (α=.25)': dict(gamma=0.25),
    'N4 +onset γ=.5 (α=.25)': dict(gamma=0.5),
    'N5 sharpened Yn (α=.25)': dict(feat='Yn_sharp'),
    'N7 trained-model Yn (α=.25)': dict(maps='B0_seed0_ES'),
    'N7 trained-model Yn (α=0)': dict(maps='B0_seed0_ES', alpha=0.0),
}
BASE = 'N0 Yn (α=.25)'


def cache_model_maps(tag='B0_seed0_ES', ckpt=None, gpu=2):
    """Full-verse posteriorgrams of a trained model for every verse -> cache/maps/<tag>/ (for N7)."""
    import torch
    from onsets_and_frames.basic_pitch_torch import BasicPitchTorch
    d = os.path.join(E.MAPS_DIR, tag); os.makedirs(d, exist_ok=True)
    ckpt = ckpt or os.path.join(L.EXP, 'train', 'B0', 'seed0', 'best_val.pt')
    m = BasicPitchTorch().to(f'cuda:{gpu}')
    m.load_state_dict(torch.load(ckpt, map_location=f'cuda:{gpu}'))
    for s in L.TRAIN + L.VAL + L.GT:
        h = np.load(os.path.join(C.HCQT_DIR, f'{s}.npz'))['hcqt']
        n, o, t = L.stitch(m, h, f'cuda:{gpu}')
        np.savez_compressed(os.path.join(d, f'{s}.npz'), note=n, onset=o, times=t)


def make_func(cfg):
    def f(stem):
        return E.align(stem, cfg)['notes']
    return f


def main():
    os.makedirs(OUT, exist_ok=True)
    have_maps = os.path.isdir(os.path.join(E.MAPS_DIR, 'B0_seed0_ES'))
    variants = {k: dict(B, **v) for k, v in VARIANTS.items() if have_maps or 'N7' not in k}
    labs = S.run_variants({k: make_func(v) for k, v in variants.items()})
    res, counts, sel = S.evaluate(labs, BASE)
    L.dump({'variants': variants, 'results': res, 'selected_on_dev': sel}, os.path.join(OUT, 'screen.json'))
    title = 'Exp 1 — Yn enhancement: E-step label quality'
    S.figures(OUT, res, labs, BASE, title)
    top = sorted([n for n in res if n != BASE], key=lambda n: -res[n]['dev v1-5']['COn_F1'])[:3]
    S.pianorolls(OUT, labs, [BASE] + top, BASE, 'Exp 1 labels (best 3 on dev)')
    for n in res:
        h = res[n]['held-out v6-20']
        print(f"{n:32s} dev COn {res[n]['dev v1-5']['COn_F1']:.3f}  held COn {h['COn_F1']:.3f} "
              f"P {h['COn_P']:.3f} R {h['COn_R']:.3f}  ≤100 {h['within_100']:.3f} ≤50 {h['within_50']:.3f}", flush=True)
    print('selected on dev:', sel)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'maps':
        cache_model_maps()
    else:
        main()
