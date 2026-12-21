"""Exp 4a/4b — ideas from Pérez-Fernández et al., "Refining audio-to-score alignment for singing voice
transcription" (SMC 2025). -> runs/261211_exp/exp4_solea/

4a  event-matching refinement on top of the frozen DTW labels (N0):
    audio onset detectors {yo, f0, flux} × ε {50, 75, 100, 150 ms} × pitch-label check {on, off} × iterations {1, 3};
    compared with the old bipartite snapping (50 / 100 ms), which gave no gain in v1.
    Also: how good is each detector by itself (event P/R/F1 vs the tapped onsets).
4b  match ratio as a reliability score: AUROC for "label within 100 ms" vs FlexDTW, and the paper's
    ">= 2.5 s fully-matched chunk" rule.
Selection (declared): best label COn F1 on dev v1-5, tie-break within-100.
"""
import itertools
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
import screen as S  # noqa: E402

C = L.C
OUT = os.path.join(L.EXP, 'exp4_solea')
DETS = ('yo', 'f0', 'flux')
EPSS = (0.05, 0.075, 0.10, 0.15)
GRID = list(itertools.product(DETS, EPSS, (True, False), (1, 3)))
BASE = 'N0 DTW only'


def gname(det, eps, lab, it):
    return f"{det} ε={int(eps * 1000)} {'pitch' if lab else 'nolab'} it{it}"


def per_stem(stem):
    base = E.align(stem, dict(feat='Yn', domain='chroma', alpha=0.25, gamma=0.0))
    out = {BASE: (base['notes'], None)}
    for b in (50, 100):
        out[f'old snapping {b} ms'] = (C.align_verse(stem, alpha=0.25, snap_ms=b)['notes'], None)
    ev = {d: E.detect_events(stem, d) for d in DETS}
    for det, eps, lab, it in GRID:
        n, m = E.refine(base['notes'], base['score_frames'], ev[det], eps, lab, it)
        out[gname(det, eps, lab, it)] = (n, m.tolist())
    rel_flex = R.per_note(base['score_frames'], base['path'], R.path_reliability(base['C'], base['path'], L=200, eps=17))
    return stem, out, {d: [e[0] for e in v] for d, v in ev.items()}, rel_flex.tolist()


def detector_quality(events):
    """Event precision / recall / F1 vs the tapped syllable onsets (±50 ms). Melisma notes have sung onsets
    too, so precision vs taps is a LOWER bound; recall is the meaningful number."""
    import mir_eval
    out = {}
    for d in DETS:
        tp = ne = nr = 0
        for s in L.GT:
            ref = np.array(C.load_gt(s)['anchor_t']); est = np.array(events[s][d])
            tp += len(mir_eval.util.match_events(ref, est, 0.05)); ne += len(est); nr += len(ref)
        out[d] = dict(P=tp / max(1, ne), R=tp / max(1, nr), F1=2 * tp / max(1, ne + nr), n_events=ne, n_taps=nr)
    return out


def reliability(raw, events, rel_flex, chosen):
    """AUROC of reliability scores for 'label within 100 ms' on the tapped notes (all 20 verses)."""
    from sklearn.metrics import roc_auc_score
    res = {}
    # scores evaluated on the labels they would mask
    for key, lab_name in (('FlexDTW (on N0 labels)', BASE), ('match ratio ±2 s (on refined labels)', chosen),
                          ('matched yes/no (on refined labels)', chosen), ('FlexDTW (on refined labels)', chosen)):
        ys, xs = [], []
        for s in L.GT:
            notes, matched = raw[s][lab_name]
            g = C.load_gt(s)
            err = np.abs(C.onset_errors(s, [n[0] for n in notes]))
            if key.startswith('FlexDTW'):
                sc = np.array(rel_flex[s])
            elif key.startswith('match ratio'):
                sc = E.match_reliability(notes, np.array(matched))
            else:
                sc = np.array(matched, float)
            ys += list(err <= .1); xs += list(sc[g['anchor_idx']])
        ys, xs = np.array(ys), np.array(xs)
        curve = []
        for keep in np.linspace(.3, 1, 15):
            thr = np.quantile(xs, 1 - keep)
            k = xs >= thr if keep < 1 else np.ones_like(ys, bool)
            curve.append((float(keep), float(ys[k].mean()), float(k.mean())))
        res[key] = dict(auroc=float(roc_auc_score(ys, xs)), base_rate=float(ys.mean()), keep_curve=curve)
    # paper's chunk rule
    ys, ks = [], []
    for s in L.GT:
        notes, matched = raw[s][chosen]
        g = C.load_gt(s)
        keep = E.chunk_keep(notes, np.array(matched))
        err = np.abs(C.onset_errors(s, [n[0] for n in notes]))
        ys += list(err <= .1); ks += list(keep[g['anchor_idx']])
    ys, ks = np.array(ys), np.array(ks)
    res['chunk rule (≥2.5 s all matched)'] = dict(kept_frac=float(ks.mean()), precision_kept=float(ys[ks].mean()) if ks.any() else 0,
                                                  base_rate=float(ys.mean()))
    return res


def main():
    os.makedirs(OUT, exist_ok=True)
    with Pool(14) as p:
        rows = p.map(per_stem, L.GT)
    raw = {s: o for s, o, _, _ in rows}
    events = {s: e for s, _, e, _ in rows}
    rel_flex = {s: r for s, _, _, r in rows}
    names = list(raw[L.GT[0]])
    labs = {n: {s: {'notes': raw[s][n][0]} for s in L.GT} for n in names}
    res, counts, sel = S.evaluate(labs, BASE)
    sel_ref = max([n for n in names if n not in (BASE,) and not n.startswith('old')],
                  key=lambda n: (res[n]['dev v1-5']['COn_F1'], res[n]['dev v1-5']['within_100']))
    dq = detector_quality(events)
    rel = reliability(raw, events, rel_flex, sel_ref)
    L.dump({'results': res, 'selected_on_dev': sel, 'selected_refinement': sel_ref, 'detector_quality': dq,
            'reliability': rel}, os.path.join(OUT, 'screen.json'))
    # figures: compact bars = base, old snapping, best config per detector (by dev)
    best_per_det = [max([gname(*g) for g in GRID if g[0] == d], key=lambda n: (res[n]['dev v1-5']['COn_F1'],
                                                                               res[n]['dev v1-5']['within_100']))
                    for d in DETS]
    show = [BASE, 'old snapping 50 ms', 'old snapping 100 ms'] + best_per_det
    S.figures(OUT, {n: res[n] for n in show}, labs, BASE,
              'Exp 4a — SOLEA event matching vs DTW-only and old snapping (best config per detector, chosen on dev)',
              order=show)
    S.pianorolls(OUT, labs, [BASE, 'old snapping 100 ms', sel_ref], BASE, 'Exp 4a labels')
    fig_grid(res)
    fig_detectors_reliability(dq, rel, sel_ref)
    for n in show:
        h = res[n]['held-out v6-20']
        print(f"{n:32s} dev {res[n]['dev v1-5']['COn_F1']:.3f} held COn {h['COn_F1']:.3f} ≤50 {h['within_50']:.3f} ≤100 {h['within_100']:.3f}")
    print('selected refinement:', sel_ref); print(json.dumps(dq, indent=1)); print(json.dumps({k: v.get('auroc', v) for k, v in rel.items()}, indent=1, ensure_ascii=False))


def fig_grid(res):
    plt = L.plt_setup()
    fig, axs = plt.subplots(2, 3, figsize=(17, 8.5))
    base = {sub: res[BASE][sub]['COn_F1'] for sub in ('dev v1-5', 'held-out v6-20')}
    rows = [f"{'pitch' if lab else 'nolab'} it{it}" for lab in (True, False) for it in (1, 3)]
    for r, sub in enumerate(('dev v1-5', 'held-out v6-20')):
        for c, det in enumerate(DETS):
            M = np.array([[res[gname(det, eps, lab, it)][sub]['COn_F1'] - base[sub] for eps in EPSS]
                          for lab in (True, False) for it in (1, 3)]) * 100
            ax = axs[r, c]
            im = ax.imshow(M, cmap='RdBu', vmin=-10, vmax=10, aspect='auto')
            for i in range(M.shape[0]):
                for j in range(M.shape[1]):
                    ax.text(j, i, f'{M[i, j]:+.1f}', ha='center', va='center', fontsize=9)
            ax.set_xticks(range(len(EPSS))); ax.set_xticklabels([f'ε={int(e * 1000)} ms' for e in EPSS])
            ax.set_yticks(range(4)); ax.set_yticklabels(rows); ax.grid(False)
            ax.set_title(f'detector {det} — {sub}', fontsize=10)
    plt.colorbar(im, ax=axs, label='Δ label COn F1 vs DTW-only (points)', fraction=.02)
    fig.suptitle(f"Exp 4a — full refinement grid: Δ label COn F1 vs DTW-only (N0 = {base['dev v1-5'] * 100:.1f} dev / "
                 f"{base['held-out v6-20'] * 100:.1f} held-out). Blue = better.", fontsize=12)
    plt.savefig(os.path.join(OUT, 'grid.png'), dpi=130, bbox_inches='tight'); plt.close()


def fig_detectors_reliability(dq, rel, sel_ref):
    plt = L.plt_setup()
    fig, axs = plt.subplots(1, 3, figsize=(18, 5))
    ax = axs[0]
    x = np.arange(len(DETS))
    for k, (m, c) in enumerate((('P', '#9ecae1'), ('R', '#3182bd'), ('F1', '#08519c'))):
        v = [dq[d][m] * 100 for d in DETS]
        ax.bar(x + (k - 1) * .27, v, .27, color=c, label=m)
        for xi, vi in zip(x + (k - 1) * .27, v):
            ax.text(xi, vi + 1, f'{vi:.0f}', ha='center', fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([f"{d}\n{dq[d]['n_events']} events" for d in DETS])
    ax.set_ylim(0, 105); ax.legend(); ax.set_title(f"audio onset detectors vs the {dq[DETS[0]]['n_taps']} tapped onsets (±50 ms)\n(precision is a lower bound: melisma onsets are not tapped)", fontsize=10)
    ax = axs[1]
    keys = [k for k in rel if 'auroc' in rel[k]]
    v = [rel[k]['auroc'] for k in keys]
    ax.barh(range(len(keys)), v, color=['#7f7f7f', '#2ca02c', '#98df8a', '#bdbdbd'][:len(keys)])
    for i, vi in enumerate(v):
        ax.text(vi + .005, i, f'{vi:.3f}', va='center')
    ax.axvline(.5, color='k', ls=':'); ax.set_xlim(.4, max(v) + .1)
    ax.set_yticks(range(len(keys))); ax.set_yticklabels(keys, fontsize=9); ax.invert_yaxis()
    ax.set_title('reliability score AUROC for "label within 100 ms"\n(tapped notes, all 20 verses; 0.5 = chance)', fontsize=10)
    ax = axs[2]
    for k, c in zip(keys, ['#7f7f7f', '#2ca02c', '#98df8a', '#bdbdbd']):
        cv = np.array(rel[k]['keep_curve'])
        ax.plot(cv[:, 2] * 100, cv[:, 1] * 100, 'o-', color=c, label=k, ms=3.5)
    ch = rel['chunk rule (≥2.5 s all matched)']
    ax.plot(ch['kept_frac'] * 100, ch['precision_kept'] * 100, '*', ms=16, color='#d62728', label='paper chunk rule (≥2.5 s)')
    ax.axvline(70, color='k', ls=':', lw=1); ax.text(70.5, ax.get_ylim()[0] + 1, 'current mask keeps 70 %', fontsize=8)
    ax.set_xlabel('% of notes kept'); ax.set_ylabel('% of kept labels within 100 ms'); ax.legend(fontsize=8)
    ax.set_title('label precision after masking (higher-left = better mask)', fontsize=10)
    fig.suptitle(f'Exp 4a/4b — detectors and reliability (refinement used: {sel_ref})', fontsize=12)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, 'detectors_reliability.png'), dpi=130); plt.close()


if __name__ == '__main__':
    main()
