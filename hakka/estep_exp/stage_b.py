"""Stage B — does the FlexDTW reliability score separate good labels from bad ones? (no training)

Per GT-anchored note (song 1 v1-20; v1 of the experiment used v1-5): label = 'reliable' if |onset error| <= 100 ms.
Scores compared:
  B0  -C[i,j] on the DTW path at the note (paper's naive baseline)
  B1  DTW-vs-FlexDTW agreement (paper), grid L in {100,200,400} frames x eps in {4,9,17} frames
      (~86.6 frames/s: L ≈ 1.2/2.3/4.6 s, eps ≈ 50/100/200 ms); hop = L/5.
Evaluated on the A1 and A* (Stage A) paths. Output: AUROC, coverage at precision >= 0.85, chosen tau.
"""
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C  # noqa: E402
import reliability as R  # noqa: E402

OUT = os.path.join(C.OUT, 'stage_b')
LS = [100, 200, 400]
EPS = [4, 9, 17]
ERR_OK = 0.10
PREC_TARGET = 0.85
DROP_FRAC = 0.30


def coverage_at_precision(score, ok, target=PREC_TARGET):
    """Largest fraction of notes keepable (top by score) with precision >= target; plus its threshold."""
    o = np.argsort(-score, kind='stable')
    s, k = score[o], ok[o].astype(float)
    prec = np.cumsum(k) / np.arange(1, len(k) + 1)
    best, tau = 0.0, np.inf
    for n in range(1, len(k) + 1):
        if n < len(k) and s[n] == s[n - 1]:
            continue                       # only cut between distinct score values
        if prec[n - 1] >= target:
            best, tau = n / len(k), s[n - 1]
    return best, float(tau)


def collect(alpha):
    """For each GT verse: path, cost, per-note errors + scores for all settings."""
    rows = {'err': [], 'B0': [], 'verse': []}
    for L in LS:
        for e in EPS:
            rows[f'B1_L{L}_e{e}'] = []
    cache = {}
    for s in C.GT_STEMS:
        r = C.align_verse(s, alpha=alpha)
        g = C.load_gt(s)
        sf = [r['score_frames'][i] for i in g['anchor_idx']]
        err = C.onset_errors(s, [n[0] for n in r['notes']])
        rows['err'] += list(err); rows['verse'] += [s] * len(err)
        rows['B0'] += list(R.per_note(sf, r['path'], R.cost_baseline(r['C'], r['path'])))
        pts = {}
        for L in LS:
            for e in EPS:
                p = R.path_reliability(r['C'], r['path'], L=L, eps=e)
                pts[(L, e)] = p
                rows[f'B1_L{L}_e{e}'] += list(R.per_note(sf, r['path'], p))
        cache[s] = (r, pts)
    return {k: np.array(v) if k != 'verse' else v for k, v in rows.items()}, cache


def main():
    os.makedirs(OUT, exist_ok=True)
    sa = json.load(open(os.path.join(C.OUT, 'stage_a', 'stage_a.json')))
    a_star = float(sa['A_star'].split('=')[1]) if '=' in sa['A_star'] else (1.0 if 'f0' in sa['A_star'] else 0.0)
    paths = {'A1 posteriorgram': 0.0, f'A* ({sa["A_star"]})': a_star}
    res, data = {}, {}
    for pname, alpha in paths.items():
        rows, cache = collect(alpha)
        ok = np.abs(rows['err']) <= ERR_OK
        data[pname] = (rows, ok, cache)
        res[pname] = {'n': int(len(ok)), 'base_rate_reliable': float(ok.mean()), 'scores': {}}
        for k in [k for k in rows if k.startswith('B')]:
            sc = rows[k]
            cov, tau = coverage_at_precision(sc, ok)
            res[pname]['scores'][k] = {'auroc': float(roc_auc_score(ok, sc)), 'coverage_at_p85': cov, 'tau': tau}
            vv = np.array(rows['verse'])
            for sub, stems in (('dev_v1_5', C.DEV_STEMS), ('held_v6_20', C.HELD_STEMS), ('clean_gt_12', C.clean_gt_stems())):
                m = np.isin(vv, stems)
                res[pname]['scores'][k][f'auroc_{sub}'] = float(roc_auc_score(ok[m], sc[m]))
        print(pname, 'base rate', ok.mean())
        for k, v in res[pname]['scores'].items():
            print(f'   {k:14s} AUROC {v["auroc"]:.3f}  cov@P{PREC_TARGET} {v["coverage_at_p85"]:.2f}  tau {v["tau"]:.3f}')

    pA = list(paths)[1]
    # choose (L, eps) by AUROC averaged over both paths (robust to which path is trained on)
    b1keys = [k for k in res[pA]['scores'] if k.startswith('B1')]
    best_key = max(b1keys, key=lambda k: np.mean([res[p]['scores'][k]['auroc'] for p in paths]))
    res['chosen'] = {'path': pA, 'score': best_key, **res[pA]['scores'][best_key],
                     'mean_auroc_both_paths': float(np.mean([res[p]['scores'][best_key]['auroc'] for p in paths])),
                     'B0': res[pA]['scores']['B0']}
    use = best_key if res[pA]['scores'][best_key]['auroc'] > res[pA]['scores']['B0']['auroc'] else 'B0'
    rows, ok, cache = data[pA]
    # tau: precision>=0.85 is unattainable at useful coverage -> fallback: drop the bottom DROP_FRAC
    tau = float(np.quantile(rows[use], DROP_FRAC))
    res['mask'] = {'score': use, 'tau': tau, 'rule': f'drop bottom {int(DROP_FRAC*100)}% (P>=0.85 unattainable)',
                   'L': int(use.split('_L')[1].split('_')[0]) if use != 'B0' else None,
                   'eps': int(use.split('_e')[1]) if use != 'B0' else None}
    kept = rows[use] >= tau
    res['mask'].update({'kept_frac': float(kept.mean()), 'precision_kept': float(ok[kept].mean()),
                        'precision_all': float(ok.mean()),
                        'precision_dropped': float(ok[~kept].mean()) if (~kept).any() else None})
    # same rule with B0 for reference
    t0 = float(np.quantile(rows['B0'], DROP_FRAC)); k0 = rows['B0'] >= t0
    res['mask_B0_reference'] = {'kept_frac': float(k0.mean()), 'precision_kept': float(ok[k0].mean())}
    # the FROZEN v1 choice (L=200, eps=17) — what training actually uses
    fk = 'B1_L200_e17'
    tf = float(np.quantile(rows[fk], DROP_FRAC)); kf = rows[fk] >= tf
    res['frozen_v1_mask'] = {'score': fk, 'auroc': res[pA]['scores'][fk]['auroc'], 'kept_frac': float(kf.mean()),
                             'precision_kept': float(ok[kf].mean()), 'precision_all': float(ok.mean()),
                             'precision_dropped': float(ok[~kf].mean())}
    vv = np.array(rows['verse'])
    for sub, stems in (('held_v6_20', C.HELD_STEMS), ('clean_gt_12', C.clean_gt_stems())):
        m = np.isin(vv, stems)
        res['frozen_v1_mask'][sub] = {'precision_all': float(ok[m].mean()), 'precision_kept': float(ok[m & kf].mean()),
                                      'kept_frac': float(kf[m].mean())}
    json.dump(res, open(os.path.join(OUT, 'stage_b.json'), 'w'), indent=2, ensure_ascii=False)
    print('chosen', res['chosen'], '\nmask', res['mask'])

    # ---------- fig 1: AUROC heatmaps (per path) with B0 reference
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, pname in zip(axs, paths):
        M = np.array([[res[pname]['scores'][f'B1_L{L}_e{e}']['auroc'] for e in EPS] for L in LS])
        im = ax.imshow(M, cmap='RdYlGn', vmin=0.4, vmax=0.9)
        for i in range(len(LS)):
            for j in range(len(EPS)):
                ax.text(j, i, f'{M[i, j]:.2f}', ha='center', va='center', fontsize=11)
        ax.set_xticks(range(len(EPS))); ax.set_xticklabels([f'{e}\n(~{e*11.5:.0f} ms)' for e in EPS])
        ax.set_yticks(range(len(LS))); ax.set_yticklabels([f'{L}\n(~{L/86.6:.1f} s)' for L in LS])
        ax.set_xlabel('ε (frames)'); ax.set_ylabel('chunk L (frames)')
        ax.set_title(f'{pname}\nB1 AUROC  (B0 baseline = {res[pname]["scores"]["B0"]["auroc"]:.2f})', fontsize=10)
    fig.colorbar(im, ax=axs, shrink=.8, label='AUROC (0.5 = chance)')
    fig.suptitle('Stage B — can the score tell |error| ≤ 100 ms notes from the rest?')
    plt.savefig(os.path.join(OUT, 'B_auroc_grid.png'), dpi=140, bbox_inches='tight'); plt.close()

    # ---------- fig 2: ROC + precision-coverage
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    for k, col, lab in [('B0', '#7f7f7f', 'B0 −cost (baseline)'), (best_key, '#2ca02c', f'B1 {best_key[3:]}')]:
        fpr, tpr, _ = roc_curve(ok, rows[k])
        ax[0].plot(fpr, tpr, color=col, lw=2, label=f'{lab}  AUROC={roc_auc_score(ok, rows[k]):.2f}')
        o = np.argsort(-rows[k], kind='stable')
        prec = np.cumsum(ok[o]) / np.arange(1, len(o) + 1)
        ax[1].plot(np.arange(1, len(o) + 1) / len(o) * 100, prec * 100, color=col, lw=2, label=lab)
    ax[0].plot([0, 1], [0, 1], 'k:', lw=.8); ax[0].set_xlabel('FPR'); ax[0].set_ylabel('TPR')
    ax[0].set_title(f'ROC on {pA}', fontsize=10); ax[0].legend(fontsize=8)
    ax[1].axhline(ok.mean() * 100, color='k', ls=':', lw=.8, label=f'no filtering ({ok.mean()*100:.0f}%)')
    ax[1].set_xlabel('% of notes kept (highest score first)'); ax[1].set_ylabel('% kept with |err| ≤ 100 ms')
    ax[1].set_title('Label precision vs coverage', fontsize=10); ax[1].legend(fontsize=8); ax[1].set_ylim(40, 102)
    for a in ax:
        a.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, 'B_roc_precision.png'), dpi=140); plt.close()

    # ---------- fig 3: score vs |error| scatter
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for a, k, lab in [(ax[0], 'B0', 'B0 −cost'), (ax[1], best_key, f'B1 {best_key[3:]}')]:
        jit = np.random.default_rng(0).normal(0, .01, len(rows[k]))
        a.scatter(np.abs(rows['err']) * 1000, rows[k] + (jit if k != 'B0' else 0), s=14,
                  c=np.where(ok, '#2ca02c', '#d62728'), alpha=.7)
        a.axvline(100, color='k', ls=':', lw=.8); a.set_xscale('symlog', linthresh=50)
        a.set_xlabel('|onset error| (ms)'); a.set_ylabel(lab); a.grid(alpha=.3)
    fig.suptitle('Stage B — per-note score vs actual error (green = ≤100 ms)')
    plt.tight_layout(); plt.savefig(os.path.join(OUT, 'B_score_vs_error.png'), dpi=140); plt.close()

    # ---------- fig 4: example path coloured by reliability
    if use != 'B0':
        L, e = res['mask']['L'], res['mask']['eps']
        s = C.GT_STEMS[2]
        r, pts = cache[s]
        rel = pts[(L, e)]
        g = C.load_gt(s)
        fig, ax = plt.subplots(figsize=(8, 7))
        ax.imshow(r['C'].T, origin='lower', cmap='gray_r', aspect='auto', vmin=0, vmax=1)
        sc = ax.scatter(r['path'][:, 0], r['path'][:, 1], c=rel, cmap='RdYlGn', s=3, vmin=0, vmax=1)
        tf = np.interp([t for t in g['anchor_t']], r['times'], np.arange(len(r['times'])))
        sfr = [r['score_frames'][i] for i in g['anchor_idx']]
        ax.plot(tf, sfr, 'c+', ms=9, mew=2, label='manual GT (syllable onset)')
        plt.colorbar(sc, label='B1 reliability')
        ax.set_xlabel('audio frame'); ax.set_ylabel('score frame'); ax.legend(loc='upper left')
        ax.set_title(f'{s}\ncost matrix + DTW path coloured by reliability', fontsize=10)
        plt.tight_layout(); plt.savefig(os.path.join(OUT, 'B_example_path.png'), dpi=130); plt.close()
    print('saved to', OUT)


if __name__ == '__main__':
    main()
