"""Label screening harness shared by Exp 1 (Yn variants), Exp 2 (alpha) and Exp 4a (SOLEA refinement).

Each variant = a function stem -> list of (on, off, pitch) labels for the 20 test verses (never trained on).
Labels are scored exactly like a model transcription (COn/COnP P/R/F1, ±50 ms) plus onset accuracy within
50/100 ms on the tapped notes. Selection rule (declared before running): best COn F1 on dev v1-5,
tie-break within-100 ms; the confirmation numbers are on held-out v6-20.
Outputs in <out>/: screen.json, bars.png, per_verse.png, pianoroll_vNN.png
"""
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lib as L  # noqa: E402

C = L.C
_FUNCS = {}


def _run(args):
    name, stem = args
    return name, stem, [tuple(map(float, n)) for n in _FUNCS[name](stem)]


def run_variants(funcs, workers=14):
    _FUNCS.clear(); _FUNCS.update(funcs)
    with Pool(workers) as p:
        out = p.map(_run, [(n, s) for n in funcs for s in L.GT])
    labs = {n: {} for n in funcs}
    for n, s, notes in out:
        labs[n][s] = {'notes': notes}
    return labs


def note_boot(e_new, e_base, thr=0.1, n=4000):
    a = (np.abs(e_new) <= thr).astype(float); b = (np.abs(e_base) <= thr).astype(float)
    idx = L.RNG.integers(0, len(a), (n, len(a)))
    d = a[idx].mean(1) - b[idx].mean(1)
    return dict(diff=float(a.mean() - b.mean()), lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)))


def evaluate(labs, base):
    res = {}
    counts = {n: L.score({s: lab[s]['notes'] for s in L.GT}) for n, lab in labs.items()}
    errs = {n: {s: L.onset_errors_labels(s, lab[s]['notes']) for s in L.GT} for n, lab in labs.items()}
    for n in labs:
        r = {}
        for sub, st in L.SUBSETS.items():
            m = L.pool(counts[n], st)
            e = np.abs(np.concatenate([errs[n][s] for s in st]))
            m.update(within_50=float((e <= .05).mean()), within_100=float((e <= .1).mean()),
                     median_abs_ms=float(np.median(e) * 1000))
            if n != base:
                m['vs_base_COn_F1'] = L.boot_diff([counts[n]], [counts[base]], st, 'COn_F1')
                m['vs_base_within100'] = note_boot(np.concatenate([errs[n][s] for s in st]),
                                                   np.concatenate([errs[base][s] for s in st]))
                m['vs_base_within50'] = note_boot(np.concatenate([errs[n][s] for s in st]),
                                                  np.concatenate([errs[base][s] for s in st]), thr=.05)
            r[sub] = m
        r['per_verse'] = {s: dict(L.pool(counts[n], [s]), within_100=float((np.abs(errs[n][s]) <= .1).mean()),
                                  within_50=float((np.abs(errs[n][s]) <= .05).mean())) for s in L.GT}
        res[n] = r
    sel = max(labs, key=lambda n: (res[n]['dev v1-5']['COn_F1'], res[n]['dev v1-5']['within_100']))
    return res, counts, sel


def figures(out, res, labs, base, title, groups=None, order=None):
    """bars.png: held-out v6-20 (main) and dev v1-5 side by side; per_verse.png: Δ vs base per verse."""
    plt = L.plt_setup()
    names = order or list(res)
    sel = max(names, key=lambda n: (res[n]['dev v1-5']['COn_F1'], res[n]['dev v1-5']['within_100']))
    # labels are 1:1 with score notes, so COn precision = recall = F1 -> show F1 only
    keys = [('COn_F1', 'COn F1 (= P = R for labels)'), ('COnP_F1', 'COnP F1'),
            ('within_50', '% tapped onsets ≤ 50 ms'), ('within_100', '% tapped onsets ≤ 100 ms')]
    fig, axs = plt.subplots(1, len(keys), figsize=(5.2 * len(keys), 0.42 * len(names) + 1.9), sharey=True)
    y = np.arange(len(names))
    for ax, (k, kl) in zip(axs, keys):
        hv = np.array([res[n]['held-out v6-20'][k] * 100 for n in names])
        dv = np.array([res[n]['dev v1-5'][k] * 100 for n in names])
        cols = ['#1f77b4' if n == base else ('#2ca02c' if n == sel else '#b0b0b0') for n in names]
        ax.barh(y, hv, color=cols, height=.7, label='held-out v6-20 (bar)')
        ax.plot(dv, y, 'D', mfc='none', mec='k', ms=6, label='dev v1-5 (◇, selection)')
        for yi, v in zip(y, hv):
            ax.text(v + .5, yi, f'{v:.1f}', va='center', fontsize=8.5)
        ax.axvline(hv[names.index(base)], color='#1f77b4', ls='--', lw=1)
        ax.set_xlim(0, max(hv.max(), dv.max()) + 7)
        ax.set_title(kl, fontsize=10.5); ax.grid(axis='y', alpha=0)
    axs[0].set_yticks(y); axs[0].set_yticklabels(names, fontsize=9.5); axs[0].invert_yaxis()
    axs[-1].legend(fontsize=8.5, loc='lower right')
    fig.suptitle(f'{title}\nblue = current E-step ({base}), green = selected on dev ({sel}); '
                 'bars = held-out v6-20, ◇ = dev v1-5', fontsize=11.5)
    plt.tight_layout(); plt.savefig(os.path.join(out, 'bars.png'), dpi=130); plt.close()

    # Δ forest plot vs base (held-out v6-20), COn F1 and within-100 with 95 % CI
    others = [n for n in names if n != base]
    fig, axs = plt.subplots(1, 3, figsize=(16, 0.42 * len(others) + 1.8), sharey=True)
    for ax, key, lab in zip(axs, ('vs_base_COn_F1', 'vs_base_within100', 'vs_base_within50'),
                            ('Δ COn F1 of labels (CI over verses)', 'Δ % onsets ≤100 ms (CI over notes)',
                             'Δ % onsets ≤50 ms (CI over notes)')):
        for i, n in enumerate(others):
            b = res[n]['held-out v6-20'][key]
            c = '#2ca02c' if b['lo'] > 0 else ('#d62728' if b['hi'] < 0 else '#7f7f7f')
            ax.plot([b['lo'] * 100, b['hi'] * 100], [i, i], color=c, lw=2.5)
            ax.plot(b['diff'] * 100, i, 'o', color=c, ms=7)
            ax.text(b['hi'] * 100, i, f"  {b['diff'] * 100:+.1f}", va='center', fontsize=8.5, color=c)
        ax.axvline(0, color='k', lw=1)
        ax.set_title(lab, fontsize=10); ax.set_xlabel('percentage points')
    axs[0].set_yticks(range(len(others))); axs[0].set_yticklabels(others, fontsize=9)
    axs[0].invert_yaxis()
    fig.suptitle(f'{title}\nDifference vs {base} on held-out v6-20 — green = significantly better, '
                 'red = significantly worse, grey = n.s.', fontsize=11)
    plt.tight_layout(); plt.savefig(os.path.join(out, 'delta_vs_base.png'), dpi=130); plt.close()

    # per-verse heatmap of Δ COn F1 vs base
    M = np.array([[res[n]['per_verse'][s]['COn_F1'] - res[base]['per_verse'][s]['COn_F1'] for s in L.GT]
                  for n in others]) * 100
    fig, ax = plt.subplots(figsize=(14, 0.42 * len(others) + 2.0))
    lim = max(5, np.abs(M).max())
    im = ax.imshow(M, cmap='RdBu', vmin=-lim, vmax=lim, aspect='auto')
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f'{M[i, j]:+.0f}', ha='center', va='center', fontsize=7.5)
    ax.set_xticks(range(20)); ax.set_xticklabels([f'v{v}' for v in range(1, 21)])
    ax.set_yticks(range(len(others))); ax.set_yticklabels(others, fontsize=9)
    ax.axvline(4.5, color='k', lw=2); ax.grid(False)
    ax.text(2, -0.8, 'dev (selection)', ha='center', fontsize=9); ax.text(12, -0.8, 'held-out (confirmation)', ha='center', fontsize=9)
    plt.colorbar(im, ax=ax, label=f'Δ label COn F1 vs {base} (points)', fraction=.03)
    base_row = ' '.join(f"{res[base]['per_verse'][s]['COn_F1'] * 100:.0f}" for s in L.GT)
    ax.set_title(f'{title}: per-verse Δ COn F1 vs {base}  (blue = better)\n{base} per verse: {base_row}', fontsize=10)
    plt.tight_layout(); plt.savefig(os.path.join(out, 'per_verse.png'), dpi=130); plt.close()


def pianorolls(out, labs, show, base, title):
    cols = dict(zip(show, ['#1f77b4' if n == base else c for n, c in zip(show, _cmap(len(show)))]))
    for v in L.PIANO_VERSES:
        s = f'{C.TEST_SONG}_verse_{v:02d}'
        L.pianoroll_figure(os.path.join(out, f'pianoroll_v{v:02d}.png'), s,
                           [(n, labs[n][s]['notes'], cols[n]) for n in show],
                           f'{title} — song 1 verse {v} ({"dev" if v <= 5 else "held-out"})', bg=C.load_bp(s)[::2])


def _cmap(n):
    # no red / green / orange: reserved for the ▼ markers of the piano rolls
    base = ['#1f77b4', '#9467bd', '#8c564b', '#17becf', '#e377c2', '#393b79', '#bcbd22', '#637939', '#7b4173',
            '#3182bd', '#843c39', '#5254a3', '#8c6d31', '#6b6ecf', '#9c9ede', '#a55194']
    return [base[i % len(base)] for i in range(n)]
