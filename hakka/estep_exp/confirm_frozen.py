"""Score the FROZEN E-step (the one training uses: α=.25, FlexDTW L=200 ε=17, drop 30%) and the OLD E-step
on all 20 GT verses, split dev (v1-5) / held-out (v6-20) / clean-GT (12 uncorrected verses).
Output: runs/261208_estep_v2/estep_frozen.json + E_estep_summary.png"""
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C  # noqa: E402
import reliability as R  # noqa: E402

SUBS = {'all 20': C.GT_STEMS, 'dev v1-5': C.DEV_STEMS, 'held-out v6-20': C.HELD_STEMS, 'clean-GT 12': C.clean_gt_stems()}


def main():
    rows = {'old': [], 'new': [], 'rel': [], 'B0': [], 'verse': []}
    for s in C.GT_STEMS:
        old = C.align_verse(s, alpha=0.0, legacy=True)
        new = C.align_verse(s, alpha=0.25)
        g = C.load_gt(s)
        sf = [new['score_frames'][i] for i in g['anchor_idx']]
        rows['old'] += list(C.onset_errors(s, [n[0] for n in old['notes']]))
        rows['new'] += list(C.onset_errors(s, [n[0] for n in new['notes']]))
        rows['rel'] += list(R.per_note(sf, new['path'], R.path_reliability(new['C'], new['path'], L=200, eps=17)))
        rows['B0'] += list(R.per_note(sf, new['path'], R.cost_baseline(new['C'], new['path'])))
        rows['verse'] += [s] * len(g['anchor_idx'])
    old, new, rel, b0 = (np.abs(np.array(rows[k])) if k in ('old', 'new') else np.array(rows[k]) for k in ('old', 'new', 'rel', 'B0'))
    vv = np.array(rows['verse'])
    tau = float(np.quantile(rel, 0.30))
    keep = rel >= tau
    ok = new <= 0.1
    out = {}
    for sub, stems in SUBS.items():
        m = np.isin(vv, stems)
        out[sub] = {'n': int(m.sum()),
                    'old_within_100': float((old[m] <= .1).mean()), 'old_within_50': float((old[m] <= .05).mean()),
                    'old_median_ms': float(np.median(old[m]) * 1000),
                    'new_within_100': float((new[m] <= .1).mean()), 'new_within_50': float((new[m] <= .05).mean()),
                    'new_median_ms': float(np.median(new[m]) * 1000),
                    'masked_kept_within_100': float(ok[m & keep].mean()), 'kept_frac': float(keep[m].mean()),
                    'auroc_B1': float(roc_auc_score(ok[m], rel[m])), 'auroc_B0': float(roc_auc_score(ok[m], b0[m]))}
    json.dump(out, open(os.path.join(C.OUT, 'estep_frozen.json'), 'w'), indent=1, ensure_ascii=False)
    for k, v in out.items():
        print(k, {a: round(b, 3) for a, b in v.items()})

    # figure: label quality of the training E-step, old vs new vs new+mask, per subset
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.6), gridspec_kw={'width_ratios': [2.2, 1]})
    ax = axs[0]
    x = np.arange(len(SUBS)); w = .26
    for k, (key, lab, col) in enumerate([('old_within_100', 'OLD E-step (framedtw, frame/86)', '#d62728'),
                                         ('new_within_100', 'NEW E-step (exact time, +0.25·f0)', '#1f77b4'),
                                         ('masked_kept_within_100', 'NEW + mask (kept 70 %)', '#2ca02c')]):
        v = [out[s][key] * 100 for s in SUBS]
        ax.bar(x + (k - 1) * w, v, w, color=col, label=lab)
        for xi, vi in zip(x, v):
            ax.text(xi + (k - 1) * w, vi + 1, f'{vi:.0f}', ha='center', fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([f'{s}\n(n={out[s]["n"]})' for s in SUBS])
    ax.set_ylabel('% of training-label onsets within 100 ms'); ax.set_ylim(0, 100)
    ax.set_title('Label quality of the E-step (manual GT, song 1)'); ax.legend(fontsize=8, loc='upper left'); ax.grid(axis='y', alpha=.3)
    ax = axs[1]
    for s, col in zip(SUBS, ['k', '#999999', '#9467bd', '#8c564b']):
        pass
    v1 = [out[s]['auroc_B1'] for s in SUBS]; v0 = [out[s]['auroc_B0'] for s in SUBS]
    ax.bar(x - .2, v0, .4, color='#7f7f7f', label='B0 cost baseline'); ax.bar(x + .2, v1, .4, color='#2ca02c', label='B1 FlexDTW (L=200, ε=17)')
    for xi, a, b in zip(x, v0, v1):
        ax.text(xi - .2, a + .01, f'{a:.2f}', ha='center', fontsize=8); ax.text(xi + .2, b + .01, f'{b:.2f}', ha='center', fontsize=8)
    ax.axhline(.5, color='k', ls=':', lw=.8)
    ax.set_xticks(x); ax.set_xticklabels(list(SUBS), fontsize=8); ax.set_ylim(.3, .9); ax.set_ylabel('AUROC (0.5 = chance)')
    ax.set_title('Can the reliability score spot bad labels?'); ax.legend(fontsize=8); ax.grid(axis='y', alpha=.3)
    plt.tight_layout(); plt.savefig(os.path.join(C.OUT, 'E_estep_summary.png'), dpi=130); plt.close()


if __name__ == '__main__':
    main()
