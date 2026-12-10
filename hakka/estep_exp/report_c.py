"""Aggregate Stage C over seeds -> stage_c_summary.json + figures."""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, '/data/hakka/mynoteem_new')
sys.path.insert(0, '/data/hakka/mynoteem_new/basic_pitch')
import common as C  # noqa: E402
import stage_c as S  # noqa: E402
from viz_common import setup_cjk_font  # noqa: E402
setup_cjk_font()

OUT = S.OUT
CF = ['C0', 'C1', 'C2', 'C3', 'C4', 'C5']
LAB = {'C0': 'C0\npretrained', 'C1': 'C1\nA1', 'C2': 'C2\nA1+mask', 'C3': 'C3\nA*',
       'C4': 'C4\nA*+mask', 'C5': 'C5\nA*+mask+EM'}
COL = {'C0': '#7f7f7f', 'C1': '#9ecae1', 'C2': '#3182bd', 'C3': '#a1d99b', 'C4': '#31a354', 'C5': '#e6550d'}


def main():
    R = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(OUT, 'results_seed[0-9].json')))]
    R = [r for r in R if 'C5' in r]
    n = len(R)
    summ = {'n_seeds': n}
    for c in CF:
        for m in ('COnP_F1', 'COn_F1', 'COnP_P', 'COnP_R', 'exact_GT_recall', 'n_est'):
            v = [r[c][m] for r in R if m in r[c]]
            if v:
                summ.setdefault(c, {})[m] = {'mean': float(np.mean(v)), 'std': float(np.std(v)), 'seeds': v}
    # paired comparisons: per seed x verse COnP F1
    pv = lambda r, c: np.array([r[c]['per_verse_COnP_F1'][s] for s in C.GT_STEMS])  # noqa: E731
    comps = [('C1', 'C0', 'current method vs no adaptation'), ('C2', 'C1', 'effect of masking (A1)'),
             ('C3', 'C1', 'effect of better cost'), ('C4', 'C3', 'effect of masking (A*)'),
             ('C4', 'C1', 'both together'), ('C5', 'C4', 'EM rounds vs one-shot'), ('C4', 'C0', 'best one-shot vs pretrained')]
    summ['paired'] = []
    for a, b, what in comps:
        d = np.concatenate([pv(r, a) - pv(r, b) for r in R])
        dm = [r[a]['COnP_F1'] - r[b]['COnP_F1'] for r in R]
        summ['paired'].append({'a': a, 'b': b, 'what': what, 'pooled_diff_mean': float(np.mean(dm)),
                               'pooled_diff_per_seed': dm, 'verse_pairs_positive': int((d > 0).sum()),
                               'verse_pairs_total': int(len(d)), 'verse_diff_mean': float(d.mean())})
    summ['C4L_rounds'] = np.mean([[x['COnP_F1'] for x in r['C4L']['rounds']] for r in R], 0).tolist()
    summ['C5_rounds'] = np.mean([[x['COnP_F1'] for x in r['C5']['rounds']] for r in R], 0).tolist()
    summ['C5_label_acc_rounds'] = np.mean([[x['label_acc_GT']['within_100'] for x in r['C5']['rounds']] for r in R], 0).tolist()
    summ['C5_label_acc50_rounds'] = np.mean([[x['label_acc_GT']['within_50'] for x in r['C5']['rounds']] for r in R], 0).tolist()
    json.dump(summ, open(os.path.join(OUT, 'stage_c_summary.json'), 'w'), indent=2, ensure_ascii=False)
    for p in summ['paired']:
        print(p)

    # ---------- fig 1: main bars
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    for a, m, t in [(ax[0], 'COnP_F1', 'Note F1 (onset ±50 ms + pitch)'), (ax[1], 'COn_F1', 'Onset-only F1 (±50 ms)')]:
        for i, c in enumerate(CF):
            mu, sd = summ[c][m]['mean'], summ[c][m]['std']
            a.bar(i, mu, yerr=sd, color=COL[c], capsize=4)
            a.scatter([i] * len(summ[c][m]['seeds']), summ[c][m]['seeds'], color='k', s=10, zorder=3)
            a.text(i, mu + sd + .005, f'{mu:.3f}', ha='center', fontsize=9)
        a.axhline(summ['C0'][m]['mean'], color='#7f7f7f', ls=':', lw=1)
        a.set_xticks(range(len(CF))); a.set_xticklabels([LAB[c] for c in CF], fontsize=9)
        a.set_title(t); a.grid(axis='y', alpha=.3)
    fig.suptitle(f'Stage C — test song 1 v1-5 (never trained on); mean ± std over {n} seeds, dots = seeds')
    plt.tight_layout(); plt.savefig(os.path.join(OUT, 'C_main_bars.png'), dpi=140); plt.close()

    # ---------- fig 2: 2x2 factorial
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    for mask, cs, col in [(False, ('C1', 'C3'), '#9ecae1'), (True, ('C2', 'C4'), '#31a354')]:
        mu = [summ[c]['COnP_F1']['mean'] for c in cs]; sd = [summ[c]['COnP_F1']['std'] for c in cs]
        ax.errorbar([0, 1], mu, yerr=sd, marker='o', capsize=4, color=col, lw=2,
                    label='mask (drop bottom 30%)' if mask else 'no mask')
    ax.axhline(summ['C0']['COnP_F1']['mean'], color='#7f7f7f', ls=':', label='C0 pretrained')
    ax.set_xticks([0, 1]); ax.set_xticklabels(['A1 posteriorgram cost', 'A* (α=.25 f0 mix)'])
    ax.set_ylabel('Note F1 (COnP)'); ax.set_title('Stage C — cost × mask (2×2)'); ax.legend(fontsize=8); ax.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, 'C_factorial.png'), dpi=140); plt.close()

    # ---------- fig 3: EM rounds vs control + label accuracy
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    rx = np.arange(len(summ['C5_rounds']))
    ep = [S.EPOCHS + S.EM_EPOCHS * k for k in rx]
    for key, col, lab in [('C5', '#e6550d', 'C5: re-align with updated model each round'),
                          ('C4L', '#31a354', 'C4L: same epochs, fixed labels (control)')]:
        allr = np.array([[x['COnP_F1'] for x in r[key]['rounds']] for r in R])
        ax[0].errorbar(ep, allr.mean(0), yerr=allr.std(0), marker='o', capsize=3, color=col, label=lab)
    ax[0].axhline(summ['C0']['COnP_F1']['mean'], color='#7f7f7f', ls=':', label='C0 pretrained')
    ax[0].set_xlabel('total training epochs (round 0 = C4)'); ax[0].set_ylabel('test Note F1 (COnP)')
    ax[0].set_title('EM rounds vs training longer'); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
    ax[1].plot(rx, np.array(summ['C5_label_acc_rounds']) * 100, 'o-', color='#e6550d', label='≤ 100 ms')
    ax[1].plot(rx, np.array(summ['C5_label_acc50_rounds']) * 100, 's--', color='#e6550d', label='≤ 50 ms')
    ax[1].set_xticks(rx); ax[1].set_xlabel('EM round (0 = pretrained basic-pitch E-step)')
    ax[1].set_ylabel('% GT syllable onsets'); ax[1].set_title('E-step label accuracy on GT verses per round')
    ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, 'C_em_rounds.png'), dpi=140); plt.close()

    # ---------- fig 4: onset-threshold robustness
    fig, ax = plt.subplots(figsize=(7, 4.2))
    th = ['0.3', '0.4', '0.5', '0.6', '0.7', '0.8']
    for c in CF[:5]:
        v = np.mean([[r[c]['onset_sweep'][t] for t in th] for r in R], 0)
        ax.plot([float(t) for t in th], v, 'o-', color=COL[c], label=c, lw=2)
    ax.axvline(0.5, color='k', ls=':', lw=.8)
    ax.set_xlabel('decoder onset threshold (0.5 = used everywhere)'); ax.set_ylabel('Note F1 (COnP)')
    ax.set_title('Stage C — robustness to the decoder onset threshold'); ax.legend(fontsize=8); ax.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, 'C_threshold_sweep.png'), dpi=140); plt.close()

    # ---------- fig 5: piano roll example (seed 0): reference vs C0 vs C4
    import torch
    from onsets_and_frames.basic_pitch_torch import BasicPitchTorch
    dev = 'cuda'
    s = C.GT_STEMS[0]
    h = np.load(os.path.join(C.HCQT_DIR, f'{s}.npz'))['hcqt']
    m0 = BasicPitchTorch().to(dev)
    m4 = BasicPitchTorch().to(dev); m4.load_state_dict(torch.load(os.path.join(OUT, 'C4_seed0.pt')))
    g = C.load_gt(s)
    fig, ax = plt.subplots(figsize=(16, 5))
    for (on, off, p), it in zip(g['ref'], g['interp']):
        ax.add_patch(plt.Rectangle((on, p - .45), off - on, .9, color='#bbbbbb' if it else '#555555', alpha=.8))
    for mdl, col, dy, lab in [(m0, '#7f7f7f', .25, 'C0 pretrained'), (m4, '#31a354', -.25, 'C4 A*+mask')]:
        nn_, oo, _ = S.stitch(mdl, h, dev)
        for on, off, p in S.decode(nn_, oo):
            ax.plot([on, off], [p + dy, p + dy], color=col, lw=2.2)
        ax.plot([], [], color=col, lw=2.2, label=lab)
    ax.add_patch(plt.Rectangle((0, 0), 0, 0, color='#555555', label='reference: manual onset (exact)'))
    ax.add_patch(plt.Rectangle((0, 0), 0, 0, color='#bbbbbb', label='reference: interpolated melisma note'))
    ps = [p for *_, p in g['ref']]
    ax.set_ylim(min(ps) - 6, max(ps) + 6); ax.set_xlim(0, 30)
    ax.set_xlabel('time (s)'); ax.set_ylabel('MIDI'); ax.legend(fontsize=8, ncol=4, loc='upper right')
    ax.set_title(f'{s} — reference notes (XML pitch, manual timing) vs transcriptions')
    plt.tight_layout(); plt.savefig(os.path.join(OUT, 'C_pianoroll_verse01.png'), dpi=130); plt.close()
    print('saved', OUT)


if __name__ == '__main__':
    main()
