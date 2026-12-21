"""Exp 0a — re-score the 261208 v2 checkpoints (P, E0-E3, ep20/ep60, 3 seeds) and the old Stage-A label
configs against the CERTIFIED ground truth.  -> runs/261211_exp/exp0_rescore/
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lib as L  # noqa: E402
import reliability as R  # noqa: E402

C = L.C
OUT = os.path.join(L.EXP, 'exp0_rescore')
OLD = os.path.join(L.ROOT, 'runs', '261208_estep_v2', 'train_compare')
RUNS = ['E0', 'E1', 'E2', 'E3']
NAMES = {'P': 'P pretrained', 'E0': 'E0 original EM', 'E1': 'E1 old labels pw3', 'E2': 'E2 new E-step',
         'E3': 'E3 new E-step + mask'}
COL = {'P': '#7f7f7f', 'E0': '#d62728', 'E1': '#ff7f0e', 'E2': '#9467bd', 'E3': '#1f77b4'}


def main(gpu=2):
    import torch
    from onsets_and_frames.basic_pitch_torch import BasicPitchTorch
    dev = f'cuda:{gpu}'
    test = L.load_test_hcqt()
    res = {}
    m = BasicPitchTorch().to(dev)
    res['P'] = {'ep20': [L.eval_maps({s: L.stitch(m, h, dev) for s, h in test.items()})[0]]}
    res['P']['ep60'] = res['P']['ep20']
    for r in RUNS:
        res[r] = {}
        for ep in (20, 60):
            res[r][f'ep{ep}'] = []
            for seed in range(3):
                m.load_state_dict(torch.load(os.path.join(OLD, f'{r}_seed{seed}_ep{ep}.pt'), map_location=dev))
                res[r][f'ep{ep}'].append(L.eval_maps({s: L.stitch(m, h, dev) for s, h in test.items()})[0])
            print(r, ep, L.pool(res[r][f'ep{ep}'][0], L.GT)['COn_F1'], flush=True)

    # labels: old Stage-A configs
    labs = {}
    for name, kw in [('A0 framedtw (old timing)', dict(alpha=0.0, legacy=True)), ('A1 posteriorgram', dict(alpha=0.0)),
                     ('A2 f0 only', dict(alpha=1.0)), ('A3 α=.25 (chosen)', dict(alpha=0.25))]:
        labs[name] = {s: {'notes': C.align_verse(s, **kw)['notes']} for s in L.GT}
    lab_m = {n: {k: L.label_metrics(v, st) for k, st in L.SUBSETS.items()} for n, v in labs.items()}
    # reliability AUROC of the frozen E-step's FlexDTW score vs "label within 100 ms"
    from sklearn.metrics import roc_auc_score
    ys, xs = [], []
    for s in L.GT:
        r = C.align_verse(s, alpha=0.25)
        rel = R.per_note(r['score_frames'], r['path'], R.path_reliability(r['C'], r['path'], L=200, eps=17))
        g = C.load_gt(s)
        e = C.onset_errors(s, [n[0] for n in r['notes']])
        ys += list(np.abs(e) <= .1); xs += list(rel[g['anchor_idx']])
    auroc = float(roc_auc_score(ys, xs))
    L.dump({'models': res, 'labels': lab_m, 'flex_auroc_all20': auroc}, os.path.join(OUT, 'rescore.json'))
    figures(res, lab_m, auroc)


def figures(res, lab_m, auroc):
    plt = L.plt_setup()
    # ---- model bars: 6 metrics x 5 systems, ep20 and ep60, held-out v6-20 + all 20
    for sub in ('held-out v6-20', 'all 20 verses'):
        st = L.SUBSETS[sub]
        fig, axs = plt.subplots(1, 2, figsize=(17, 5.2), sharey=True)
        for ax, ep in zip(axs, ('ep20', 'ep60')):
            keys = L.METRIC_KEYS
            sysn = ['P'] + RUNS
            w = .8 / len(sysn)
            for k, sname in enumerate(sysn):
                vals = np.array([[L.pool(c, st)[m] for m in keys] for c in res[sname][ep]])
                mu, sd = vals.mean(0) * 100, vals.std(0) * 100
                x = np.arange(len(keys)) + (k - (len(sysn) - 1) / 2) * w
                ax.bar(x, mu, w, yerr=sd, color=COL[sname], label=NAMES[sname], capsize=2)
                for xi, v in zip(x, mu):
                    ax.text(xi, v + 1.2, f'{v:.0f}', ha='center', fontsize=7)
            ax.set_xticks(np.arange(len(keys))); ax.set_xticklabels([L.METRIC_LABEL[k].replace(' (', '\n(') for k in keys], fontsize=8.5)
            ax.set_title(f'{ep} (mean ± sd over 3 seeds)')
            ax.set_ylim(0, 100)
        axs[0].set_ylabel('%'); axs[0].legend(fontsize=8.5, loc='upper right')
        fig.suptitle(f'Exp 0a — 261208 checkpoints re-scored with the CERTIFIED GT — {sub}', fontsize=12)
        plt.tight_layout(); plt.savefig(os.path.join(OUT, f'models_{sub.split()[0]}.png'), dpi=130); plt.close()
    # ---- labels bars
    fig, ax = plt.subplots(figsize=(13, 4.8))
    keys = ['within_50', 'within_100', 'COn_P', 'COn_R', 'COn_F1', 'COnP_F1']
    names = list(lab_m)
    cols = ['#d62728', '#ff7f0e', '#9467bd', '#1f77b4']
    w = .8 / len(names)
    for k, n in enumerate(names):
        v = [lab_m[n]['all 20 verses'][m] * 100 for m in keys]
        x = np.arange(len(keys)) + (k - (len(names) - 1) / 2) * w
        ax.bar(x, v, w, color=cols[k], label=n)
        for xi, vi in zip(x, v):
            ax.text(xi, vi + 1, f'{vi:.0f}', ha='center', fontsize=7.5)
    ax.set_xticks(range(len(keys))); ax.set_xticklabels(['onsets ≤50 ms', 'onsets ≤100 ms', 'COn P', 'COn R', 'COn F1', 'COnP F1'])
    ax.set_ylim(0, 100); ax.set_ylabel('%'); ax.legend(fontsize=9)
    ax.set_title(f'Exp 0a — E-step LABEL quality vs certified GT (song 1, all 20 verses); FlexDTW reliability AUROC = {auroc:.2f}')
    plt.tight_layout(); plt.savefig(os.path.join(OUT, 'labels.png'), dpi=130); plt.close()


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 2)
