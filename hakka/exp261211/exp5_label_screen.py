"""Exp 5 (label part) — do the Exp 1 and Exp 4a winners stack? Label screen only.
-> runs/261211_exp/exp5_labels/
  N0          current E-step (Yn chroma, α=.25)
  N3          Exp 1 winner: pitch-domain Yn (α=.25)
  N0+SOLEA    Exp 4a winner on top of N0: flux events, ε=100 ms, no label check, 1 iteration
  N3+SOLEA    both
  (+ the α-G / α-T variants if Exp 2 produced learned.json)
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import estep2 as E  # noqa: E402
import lib as L  # noqa: E402
import screen as S  # noqa: E402

OUT = os.path.join(L.EXP, 'exp5_labels')
B = dict(feat='Yn', domain='chroma', alpha=0.25, gamma=0.0)
SOL = dict(det='flux', eps=0.10, label=False, iters=1)


def lab_fn(cfg, refine):
    def f(stem):
        r = E.align(stem, cfg)
        if not refine:
            return r['notes']
        ev = E.detect_events(stem, refine['det'])
        return E.refine(r['notes'], r['score_frames'], ev, refine['eps'], refine['label'], refine['iters'])[0]
    return f


def main():
    os.makedirs(OUT, exist_ok=True)
    funcs = {'N0 (current)': lab_fn(B, None), 'N3 pitch-domain': lab_fn(dict(B, domain='pitch'), None),
             'N0 + SOLEA': lab_fn(B, SOL), 'N3 + SOLEA': lab_fn(dict(B, domain='pitch'), SOL)}
    lp = os.path.join(L.EXP, 'exp2_alpha', 'learned.json')
    if os.path.isfile(lp):
        lr = json.load(open(lp))
        if 'G' in lr and 'alpha' in lr['G']:
            funcs[f"N0 α-G={lr['G']['alpha']:.2f} + SOLEA"] = lab_fn(dict(B, alpha=lr['G']['alpha']), SOL)
    labs = S.run_variants(funcs)
    base = 'N0 (current)'
    res, counts, sel = S.evaluate(labs, base)
    L.dump({'results': res, 'selected_on_dev': sel}, os.path.join(OUT, 'screen.json'))
    S.figures(OUT, res, labs, base, 'Exp 5 — do the label improvements stack?')
    S.pianorolls(OUT, labs, list(funcs), base, 'Exp 5 labels')
    for n in res:
        h = res[n]['held-out v6-20']
        print(f"{n:28s} dev {res[n]['dev v1-5']['COn_F1']:.3f} held COn {h['COn_F1']:.3f} ≤50 {h['within_50']:.3f} ≤100 {h['within_100']:.3f}")
    print('selected', sel)


if __name__ == '__main__':
    main()
