"""Stage A — which alignment cost gives the most accurate labels? (no training)

Ground truth: manual syllable onsets, song 1 verses 1-20 (v2; v1 used verses 1-5 only).
Every summary is also split: dev = v1-5 (used for selection in v1), held-out = v6-20.
Configs (only the audio feature of the DTW cost changes; snapping off):
  A0     framedtw as used so far (posteriorgram chroma, frame->time = frame/86)
  A1     posteriorgram chroma, exact basic-pitch frame times            (baseline for the rest)
  A2     f0 (pyin) chroma
  A3-a   alpha*f0 + (1-alpha)*posteriorgram, alpha in {.25,.5,.75}
Then bipartite onset snapping (B in {50,100,200} ms) on A1 and on the best cost A*.
Selection rule (declared up front): primary = % notes within 100 ms, tiebreak = median |error|.
"""
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C  # noqa: E402
sys.path.insert(0, '/data/hakka/mynoteem_new/basic_pitch')
from viz_common import setup_cjk_font  # noqa: E402
setup_cjk_font()

OUT = os.path.join(C.OUT, 'stage_a')
COST_CFGS = {'A0 framedtw (old timing)': dict(alpha=0.0, legacy=True),
             'A1 posteriorgram': dict(alpha=0.0),
             'A2 f0': dict(alpha=1.0),
             'A3 α=.25': dict(alpha=0.25),
             'A3 α=.50': dict(alpha=0.5),
             'A3 α=.75': dict(alpha=0.75)}
SNAPS = [0, 50, 100, 200]
RNG = np.random.default_rng(0)


def run(cfg):
    errs, per_verse, onsets = [], {}, {}
    for s in C.GT_STEMS:
        r = C.align_verse(s, **cfg)
        on = [n[0] for n in r['notes']]
        e = C.onset_errors(s, on)
        errs.append(e); per_verse[s] = e; onsets[s] = on
    return np.concatenate(errs), per_verse, onsets


def summ(e):
    a = np.abs(e)
    return {'n': int(len(a)), 'median_abs_ms': float(np.median(a) * 1000),
            'mean_signed_ms': float(np.mean(e) * 1000),
            'within_50': float((a <= .05).mean()), 'within_100': float((a <= .1).mean()),
            'within_200': float((a <= .2).mean())}


def paired_boot(e_new, e_base, thr=0.1, n=5000):
    """95% CI of the difference in 'fraction within thr' (new - base), resampling notes (paired)."""
    a = (np.abs(e_new) <= thr).astype(float)
    b = (np.abs(e_base) <= thr).astype(float)
    idx = RNG.integers(0, len(a), (n, len(a)))
    d = a[idx].mean(1) - b[idx].mean(1)
    return float(a.mean() - b.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def main():
    os.makedirs(OUT, exist_ok=True)
    res, errs, pv, ons = {}, {}, {}, {}
    for name, cfg in COST_CFGS.items():
        e, p, o = run(cfg)
        errs[name], pv[name], ons[name] = e, p, o
        res[name] = summ(e)
        res[name]['dev_v1_5'] = summ(np.concatenate([p[s] for s in C.DEV_STEMS]))
        res[name]['held_v6_20'] = summ(np.concatenate([p[s] for s in C.HELD_STEMS]))
        res[name]['clean_gt_12'] = summ(np.concatenate([p[s] for s in C.clean_gt_stems()]))
        print(f'{name:28s} {res[name]}', flush=True)
    cost_names = [n for n in COST_CFGS if not n.startswith('A0')]
    best = max(cost_names, key=lambda n: (res[n]['within_100'], -res[n]['median_abs_ms']))
    base = 'A1 posteriorgram'
    for n in COST_CFGS:
        if n != base:
            res[n]['vs_A1_within100_diff_CI'] = paired_boot(errs[n], errs[base])
    print('A* =', best)

    # snapping sweep on A1 and A*
    snap_res = {}
    for nm in dict.fromkeys([base, best]):
        snap_res[nm] = {}
        for b in SNAPS:
            e, p, o = run(dict(COST_CFGS[nm], snap_ms=b))
            snap_res[nm][b] = summ(e)
            snap_res[nm][b]['vs_nosnap_within50_diff_CI'] = paired_boot(e, errs[nm], thr=0.05)
            snap_res[nm][b]['vs_nosnap_within100_diff_CI'] = paired_boot(e, errs[nm])
            if b:
                errs[f'{nm} +snap{b}'] = e
                ons[f'{nm} +snap{b}'] = o
            print(f'  {nm} snap {b}: {snap_res[nm][b]}', flush=True)
    best_snap = max(SNAPS, key=lambda b: (snap_res[best][b]['within_100'], -snap_res[best][b]['median_abs_ms']))
    json.dump({'cost': res, 'snap': snap_res, 'A_star': best, 'A_star_snap_ms': best_snap,
               'n_gt_notes': res[base]['n']},
              open(os.path.join(OUT, 'stage_a.json'), 'w'), indent=2, ensure_ascii=False)

    # ---------- fig 1: accuracy bars
    names = list(COST_CFGS)
    fig, ax = plt.subplots(figsize=(11, 4.6))
    w = 0.26
    x = np.arange(len(names))
    for k, (key, lab, col) in enumerate([('within_50', '≤ 50 ms', '#9ecae1'),
                                          ('within_100', '≤ 100 ms', '#3182bd'),
                                          ('within_200', '≤ 200 ms', '#08519c')]):
        v = [res[n][key] * 100 for n in names]
        ax.bar(x + (k - 1) * w, v, w, label=lab, color=col)
        for xi, vi in zip(x, v):
            ax.text(xi + (k - 1) * w, vi + 1, f'{vi:.0f}', ha='center', fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=9)
    ax.set_ylabel('% of GT syllable onsets'); ax.set_ylim(0, 105)
    ax.set_title(f'Stage A — label onset accuracy vs manual GT (n={res[base]["n"]} notes, song 1 v1-20, no snapping)')
    ax.legend(loc='upper left', ncol=3); ax.grid(axis='y', alpha=.3)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, 'A_accuracy_bars.png'), dpi=140); plt.close()

    # ---------- fig 2: CDF of |error|
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for n in names + [f'{best} +snap{best_snap}'] * (best_snap > 0):
        a = np.sort(np.abs(errs[n])) * 1000
        ax.plot(a, np.arange(1, len(a) + 1) / len(a) * 100, label=n,
                lw=2.4 if n in (base, best) or 'snap' in n else 1.3,
                ls='--' if 'snap' in n else '-')
    for t in (50, 100, 200):
        ax.axvline(t, color='grey', lw=.6, ls=':')
    ax.set_xlim(0, 600); ax.set_xlabel('|onset error| (ms)'); ax.set_ylabel('% of notes ≤ x')
    ax.set_title('Stage A — cumulative onset-error distribution'); ax.legend(fontsize=8); ax.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, 'A_error_cdf.png'), dpi=140); plt.close()

    # ---------- fig 3: per-verse median error
    fig, ax = plt.subplots(figsize=(11, 4.2))
    for n in names:
        ax.plot(range(1, len(C.GT_STEMS) + 1), [np.median(np.abs(pv[n][s])) * 1000 for s in C.GT_STEMS], 'o-', label=n,
                lw=2.4 if n in (base, best) else 1.2)
    ax.axvspan(.5, 5.5, color='grey', alpha=.12, label='dev (v1 selection)'); ax.set_xticks(range(1, len(C.GT_STEMS) + 1)); ax.set_xlabel('verse'); ax.set_ylabel('median |onset error| (ms)')
    ax.set_title('Stage A — per-verse median error (lower = better)'); ax.legend(fontsize=8); ax.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, 'A_per_verse.png'), dpi=140); plt.close()

    # ---------- fig 4: snapping sweep
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for nm, col in zip(snap_res, ['#d62728', '#2ca02c']):
        ax[0].plot(SNAPS, [snap_res[nm][b]['within_50'] * 100 for b in SNAPS], 'o-', color=col, label=nm)
        ax[1].plot(SNAPS, [snap_res[nm][b]['median_abs_ms'] for b in SNAPS], 'o-', color=col, label=nm)
    ax[0].set_ylabel('% within 50 ms'); ax[1].set_ylabel('median |error| (ms)')
    for a in ax:
        a.set_xlabel('bipartite snapping window B (ms), 0 = off'); a.grid(alpha=.3); a.legend(fontsize=8)
    fig.suptitle('Stage A — effect of onset snapping on label accuracy')
    plt.tight_layout(); plt.savefig(os.path.join(OUT, 'A_snapping.png'), dpi=140); plt.close()

    # ---------- fig 5: example verse
    s = C.GT_STEMS[0]
    note, _, times = C.load_bp(s)
    midi, vp = C.f0_on_grid(s, times)
    g = C.load_gt(s)
    sh = C.octave_shift(s)
    notes, lyr = C.load_score(s)
    fig, ax = plt.subplots(figsize=(16, 5.2))
    ax.imshow(note.T, origin='lower', aspect='auto', cmap='Greys', vmin=0, vmax=0.8,
              extent=[times[0], times[-1], C.MIDI_LOW - .5, C.MIDI_LOW + 87.5])
    ax.plot(times, np.where(vp > .3, midi, np.nan), color='#1f77b4', lw=1.2, label='f0 (pyin)')
    for t in g['anchor_t']:
        ax.axvline(t, color='black', lw=.8, alpha=.6)
    for nm, col, dy in [(base, '#d62728', 0.35), (best, '#2ca02c', -0.35)]:
        for i in g['anchor_idx']:
            ax.plot(ons[nm][s][i], notes[i][2] + sh + dy, 'v' if dy > 0 else '^', color=col, ms=7)
        ax.plot([], [], 'v' if dy > 0 else '^', color=col, label=f'{nm} onset')
    for i, t in zip(g['anchor_idx'], g['anchor_t']):
        ax.text(t, notes[i][2] + sh + 1.3, lyr[i], fontsize=8, ha='center')
    ax.plot([], [], color='black', label='manual GT onset')
    ps = [p + sh for _, _, p in notes]
    ax.set_ylim(min(ps) - 5, max(ps) + 4); ax.set_xlim(0, times[-1])
    ax.set_xlabel('time (s)'); ax.set_ylabel('MIDI (sung octave)')
    ax.set_title(f'{s}: basic-pitch posteriorgram (grey) + f0 (blue); predicted syllable onsets vs manual GT (black lines)')
    ax.legend(loc='upper right', fontsize=8, ncol=4)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, 'A_example_verse01.png'), dpi=130); plt.close()
    print('saved to', OUT)


if __name__ == '__main__':
    main()
