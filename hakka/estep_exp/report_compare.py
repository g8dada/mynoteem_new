"""Aggregate train_compare.py (3 seeds) -> summary json + figures in runs/261208_estep_v2/train_compare/."""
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
sys.path.insert(0, '/data/hakka/basic-pitch')
import common as C  # noqa: E402
import train_compare as TC  # noqa: E402
sys.path.insert(0, '/data/hakka/mynoteem_new/basic_pitch')
from viz_common import setup_cjk_font  # noqa: E402
setup_cjk_font()

OUT = TC.OUT
RUNS = ['E0', 'E1', 'E2', 'E3']
LAB = {'P': 'P  pretrained (no training)',
       'E0': 'E0 original EM (old labels, pw50, re-align /15 ep)',
       'E1': 'E1 old labels, one-shot, pw3',
       'E2': 'E2 new E-step, no mask, pw3',
       'E3': 'E3 new E-step + mask, pw3  (CHOSEN)'}
COL = {'P': '#7f7f7f', 'E0': '#d62728', 'E1': '#ff7f0e', 'E2': '#1f77b4', 'E3': '#2ca02c'}
SUBSETS = {'all 20 verses': C.GT_STEMS, 'held-out v6-20': C.HELD_STEMS, 'clean-GT 12 verses': C.clean_gt_stems()}
METRICS = [('COn_F1', 'onset F1 (COn)'), ('COnP_F1', 'onset+pitch F1 (COnP)'),
           ('COn_P', 'onset precision'), ('COn_R', 'onset recall'), ('syllable_recall', 'manual-syllable recall')]
READ = (20, 60)
RNG = np.random.default_rng(0)


def load():
    seeds = {}
    for p in sorted(glob.glob(os.path.join(OUT, 'curves_seed*.json'))):
        d = json.load(open(p))
        if all(r in d and len(d[r]['epochs']) == TC.EPOCHS for r in RUNS):
            seeds[int(p.split('seed')[1].split('.')[0])] = d
    return seeds


def curve(seeds, run, metric, stems):
    """(n_seeds, n_epochs) array; P is constant."""
    out = []
    for d in seeds.values():
        if run == 'P':
            out.append([TC.pool(d['P'], stems)[metric]] * TC.EPOCHS)
        else:
            out.append([TC.pool(c, stems)[metric] for c in d[run]['epochs']])
    return np.array(out)


def counts_at(seeds, run, ep):
    return [d['P'] if run == 'P' else d[run]['epochs'][ep - 1] for d in seeds.values()]


def boot_diff(seeds, a, b, ep, stems, metric='COn_F1', n=5000):
    """Paired bootstrap over VERSES of (a - b), seed-averaged pooled metric. Returns (diff, lo, hi, wins)."""
    ca, cb = counts_at(seeds, a, ep), counts_at(seeds, b, ep)

    def val(cs, ss):
        return np.mean([TC.pool(c, ss)[metric] for c in cs])
    d0 = val(ca, stems) - val(cb, stems)
    st = np.array(stems)
    ds = []
    for _ in range(n):
        ss = list(st[RNG.integers(0, len(st), len(st))])
        ds.append(val(ca, ss) - val(cb, ss))
    wins = sum(np.mean([TC.pool(c, [s])[metric] for c in ca]) > np.mean([TC.pool(c, [s])[metric] for c in cb])
               for s in stems)
    return float(d0), float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5)), int(wins)


def main():
    seeds = load()
    n = len(seeds)
    print('seeds', list(seeds))
    summ = {'n_seeds': n, 'readout': {}, 'paired': {}, 'peak_epoch': {}}
    for sub, stems in SUBSETS.items():
        summ['readout'][sub] = {}
        for ep in READ:
            summ['readout'][sub][ep] = {}
            for r in ['P'] + RUNS:
                summ['readout'][sub][ep][r] = {m: [float(curve(seeds, r, m, stems)[:, ep - 1].mean()),
                                                   float(curve(seeds, r, m, stems)[:, ep - 1].std())]
                                               for m, _ in METRICS}
        summ['paired'][sub] = {}
        for ep in READ:
            for a, b in [('E3', 'E0'), ('E3', 'P'), ('E0', 'P'), ('E1', 'E0'), ('E2', 'E1'), ('E3', 'E2')]:
                for m in ('COn_F1', 'COnP_F1'):
                    summ['paired'][sub][f'{a}-{b} ep{ep} {m}'] = boot_diff(seeds, a, b, ep, stems, m)
        summ['peak_epoch'][sub] = {r: int(np.argmax(curve(seeds, r, 'COn_F1', stems).mean(0)) + 1) for r in RUNS}
    json.dump(summ, open(os.path.join(OUT, 'compare_summary.json'), 'w'), indent=1, ensure_ascii=False)

    ep_x = np.arange(1, TC.EPOCHS + 1)

    def draw(ax, metric, stems, legend=False):
        for r in ['P'] + RUNS:
            c = curve(seeds, r, metric, stems)
            m, s = c.mean(0), c.std(0)
            ax.plot(ep_x, m, color=COL[r], lw=2.6 if r == 'E3' else 1.6, ls='--' if r == 'P' else '-', label=LAB[r])
            ax.fill_between(ep_x, m - s, m + s, color=COL[r], alpha=.15)
        for e in (16, 31, 46):
            ax.axvline(e - .5, color=COL['E0'], lw=.6, ls=':')
        for e in READ:
            ax.axvline(e, color='k', lw=.8, alpha=.4)
        ax.set_xlabel('epoch'); ax.grid(alpha=.3)
        if legend:
            ax.legend(fontsize=7.5, loc='lower right')

    # ---- fig 1: main metrics, all 20 verses
    fig, axs = plt.subplots(2, 2, figsize=(13, 8.5))
    for ax, (m, lab) in zip(axs.flat, [METRICS[0], METRICS[1], METRICS[2], METRICS[3]]):
        draw(ax, m, C.GT_STEMS, legend=(m == 'COn_F1')); ax.set_ylabel(lab); ax.set_title(lab)
    fig.suptitle(f'Test song 1, all 20 verses (manual onsets, 50 ms) — mean ± std over {n} seeds\n'
                 'red dotted = original-EM re-alignment points; black = pre-declared read-outs (ep 20, ep 60)', fontsize=11)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, 'T_curves.png'), dpi=130); plt.close()

    # ---- fig 2: COn F1 on the three subsets
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.6), sharey=True)
    for ax, (sub, stems) in zip(axs, SUBSETS.items()):
        draw(ax, 'COn_F1', stems, legend=(sub == 'all 20 verses')); ax.set_title(f'{sub} (n={len(stems)})')
    axs[0].set_ylabel('onset F1 (COn)')
    fig.suptitle('Robustness: same curves on held-out verses only / on verses whose GT needed no time correction')
    plt.tight_layout(); plt.savefig(os.path.join(OUT, 'T_curves_subsets.png'), dpi=130); plt.close()

    # ---- fig 3: read-out bars
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, (m, lab) in zip(axs, [METRICS[0], METRICS[1], METRICS[4]]):
        x = np.arange(len(READ)); w = 0.16
        for k, r in enumerate(['P'] + RUNS):
            vals = [curve(seeds, r, m, C.GT_STEMS)[:, ep - 1] for ep in READ]
            ax.bar(x + (k - 2) * w, [v.mean() for v in vals], w, color=COL[r], label=LAB[r])
            for xi, v in zip(x, vals):
                ax.scatter([xi + (k - 2) * w] * len(v), v, s=8, color='k', zorder=3)
                ax.text(xi + (k - 2) * w, v.mean() + .01, f'{v.mean():.2f}', ha='center', fontsize=7)
        ax.set_xticks(x); ax.set_xticklabels([f'epoch {e}' for e in READ]); ax.set_title(lab); ax.grid(axis='y', alpha=.3)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=5, fontsize=8)
    fig.suptitle('Read-out at the pre-declared epochs — all 20 verses (bars = mean, dots = seeds)')
    plt.tight_layout(rect=(0, .07, 1, 1)); plt.savefig(os.path.join(OUT, 'T_readout_bars.png'), dpi=130); plt.close()

    # ---- fig 4: per-verse COn F1 at epoch 20
    fig, ax = plt.subplots(figsize=(13, 4.4))
    for r in ['P', 'E0', 'E1', 'E3']:
        v = [np.mean([TC.pool(c, [s])['COn_F1'] for c in counts_at(seeds, r, 20)]) for s in C.GT_STEMS]
        ax.plot(range(1, 21), v, 'o-', color=COL[r], label=LAB[r], lw=2.4 if r == 'E3' else 1.2)
    for s in C.GT_STEMS:
        if s in C.gt_offsets():
            ax.axvspan(int(s[-2:]) - .4, int(s[-2:]) + .4, color='gold', alpha=.25)
    ax.axvspan(.5, 5.5, color='grey', alpha=.1)
    ax.set_xticks(range(1, 21)); ax.set_xlabel('verse (grey = dev v1-5, gold = GT time-corrected)')
    ax.set_ylabel('onset F1 (COn)'); ax.set_title('Per-verse onset F1 at epoch 20 (mean of seeds)')
    ax.legend(fontsize=7.5); ax.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, 'T_per_verse.png'), dpi=130); plt.close()

    # ---- fig 5: piano roll on a held-out verse
    import torch
    from onsets_and_frames.basic_pitch_torch import BasicPitchTorch
    import stage_c as SC
    s = C.GT_STEMS[8]
    h = np.load(os.path.join(C.HCQT_DIR, f'{s}.npz'))['hcqt']
    g = C.load_gt(s)
    fig, axs = plt.subplots(3, 1, figsize=(15, 8.5), sharex=True)
    for ax, (r, ck) in zip(axs, [('P', None), ('E0', 'E0_seed0_ep20.pt'), ('E3', 'E3_seed0_ep20.pt')]):
        m = BasicPitchTorch().to('cuda')
        if ck:
            m.load_state_dict(torch.load(os.path.join(OUT, ck)))
        note, onset, _ = SC.stitch(m, h, 'cuda')
        est = SC.decode(note, onset)
        for (a, b, p), it in zip(g['ref'], g['interp']):
            ax.add_patch(plt.Rectangle((a, p - .45), b - a, .9, color='#bbbbbb' if it else '#555555', alpha=.6))
        for a, b, p in est:
            ax.add_patch(plt.Rectangle((a, p - .3), b - a, .6, fill=False, ec=COL[r], lw=1.3))
        for t in g['anchor_t']:
            ax.axvline(t, color='k', lw=.4, alpha=.4)
        ps = [p for _, _, p in g['ref']]
        ax.set_ylim(min(ps) - 8, max(ps) + 14); ax.set_ylabel('MIDI')
        sc = TC.pool(TC.score_counts({s: est}), [s])
        ax.set_title(f'{LAB[r]} — {len(est)} notes, COn F1 {sc["COn_F1"]:.2f}, COnP F1 {sc["COnP_F1"]:.2f}', fontsize=9)
    axs[-1].set_xlim(0, max(b for _, b, _ in g['ref']) + 1); axs[-1].set_xlabel('time (s)')
    fig.suptitle(f'{s} (held-out): grey = reference (dark = manual syllable, light = interpolated melisma note), '
                 'boxes = model notes, epoch 20, seed 0', fontsize=10)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, 'T_pianoroll_v09.png'), dpi=120); plt.close()
    print(json.dumps(summ['readout']['all 20 verses'], indent=0)[:3000])
    print('saved to', OUT)


if __name__ == '__main__':
    main()
