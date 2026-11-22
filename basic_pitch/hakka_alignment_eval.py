"""Task 4 (eval) — COn / COnP / COnPOff precision-recall-F1 for the alignment.

For each verse we score the ZERO-SHOT TRANSCRIPTION against the ALIGNED SCORE
(pseudo-ground-truth): every score note is retimed into audio-seconds using the
alignment's own matched (scoreTick -> performance-second) anchors, interpolated
piecewise-linearly so the mapping follows the performance tempo. Then mir_eval
scores transcription(estimate) vs aligned-score(reference) exactly like
test_mirst_zeroshot.py:
    COn     : onset within 50 ms (pitch-agnostic)
    COnP    : + pitch within 50 cents
    COnPOff : + offset within 50 ms

So this measures how well the transcription agrees with the score once the
alignment puts them on a common clock — i.e. alignment + transcription quality.
(Precision penalizes extra transcribed notes; recall penalizes score notes the
alignment could not place onto a matching transcription note.)

Inputs (read-only): hakka_alignment/<stem>_match.txt + <stem>_fmt3x.txt
Outputs:
    hakka_alignment_eval/alignment_results.json   per-verse + aggregate P/R/F1
    hakka_alignment_eval/alignment_metrics.png    grouped bar chart (mean ± std)
    hakka_alignment_eval/alignment_f1_hist.png    per-verse F1 histograms

Usage:
    python hakka_alignment_eval.py [--limit N]
"""

import argparse
import glob
import json
import os
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import mir_eval
import numpy as np

from viz_common import setup_cjk_font
setup_cjk_font()

HERE      = os.path.dirname(os.path.abspath(__file__))
ALIGN_DIR = os.path.join(HERE, 'hakka_alignment')
OUT_DIR   = os.path.join(HERE, 'hakka_alignment_eval')

ONSET_TOL  = 0.05   # 50 ms
OFFSET_TOL = 0.05   # 50 ms
PITCH_TOL  = 50.0   # cents

STEP2SEMI = {'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}
_NOTE_RE  = re.compile(r'^([A-G])(b+|#+)?(-?\d+)$')
_ID_RE    = re.compile(r'^P\S*-\d+-\d+$')


def sitch_to_midi(s):
    m = _NOTE_RE.match(s)
    if not m:
        return None
    step, acc, octv = m.group(1), m.group(2) or '', int(m.group(3))
    return 12 * (octv + 1) + STEP2SEMI[step] + acc.count('#') - acc.count('b')


def parse_fmt3x(path):
    """[(onset_tick, dur_ticks, midi_pitch), ...] for every pitched score note."""
    notes = []
    with open(path) as f:
        for ln in f:
            if ln.startswith('//'):
                continue
            c = ln.rstrip('\n').split('\t')
            if len(c) < 8 or not c[0].lstrip('-').isdigit() or c[6] != 'chord':
                continue
            tick, dur = int(c[0]), int(c[7])
            for t in c:
                mp = sitch_to_midi(t)
                if mp is not None:
                    notes.append((tick, dur, mp))
                    break   # monophonic score: one pitch per line
    return notes


def parse_match(path):
    """(perf_notes, anchors)
       perf_notes: [(onset_s, offset_s, midi), ...]  the transcription (normalized pitch)
       anchors:    [(score_tick, perf_onset_s), ...]  matched pairs -> tempo map."""
    perf, anchors = [], []
    with open(path) as f:
        for ln in f:
            if ln.startswith('/'):
                continue
            c = ln.split()
            if len(c) < 11:
                continue
            mp = sitch_to_midi(c[3])
            if mp is None:
                continue
            on, off = float(c[1]), float(c[2])
            perf.append((on, off, mp))
            if c[9] != '*' and c[8].lstrip('-').isdigit() and int(c[8]) >= 0:
                anchors.append((int(c[8]), on))
    return perf, anchors


def build_tick2sec(anchors):
    """Piecewise-linear scoreTick -> second map from matched anchors."""
    if len(anchors) < 2:
        # fallback: assume 1 quarter-note (TPQN~10080) per second from the one anchor
        if anchors:
            t0, s0 = anchors[0]
            return lambda tk: s0 + (tk - t0) / 10080.0
        return lambda tk: tk / 10080.0
    # collapse duplicate ticks (average), keep xp strictly increasing
    by_tick = {}
    for tk, s in anchors:
        by_tick.setdefault(tk, []).append(s)
    xs = sorted(by_tick)
    ys = [float(np.mean(by_tick[t])) for t in xs]
    xp = np.array(xs, float)
    fp = np.array(ys, float)
    return lambda tk: float(np.interp(tk, xp, fp))


def aligned_score_notes(fmt3x_path, tick2sec):
    """Retime every score note into audio seconds -> [(onset_s, offset_s, midi)]."""
    out = []
    for tick, dur, pit in parse_fmt3x(fmt3x_path):
        on = tick2sec(tick)
        off = tick2sec(tick + dur)
        if off <= on:
            off = on + 1e-3
        out.append((on, off, pit))
    out.sort()
    return out


def _midi_to_hz(ms):
    return 440.0 * (2.0 ** ((np.array(ms, dtype=float) - 69) / 12.0))


def evaluate(est_notes, ref_notes):
    """COn / COnP / COnPOff P/R/F1. est = transcription, ref = aligned score."""
    empty = {m: {'p': 0.0, 'r': 0.0, 'f1': 0.0} for m in ('COn', 'COnP', 'COnPOff')}
    if not est_notes or not ref_notes:
        return empty

    ref_iv = np.array([[o, f] for o, f, _ in ref_notes], dtype=float)
    ref_hz = _midi_to_hz([m for _, _, m in ref_notes])
    est_iv = np.array([[o, f] for o, f, _ in est_notes], dtype=float)
    est_hz = _midi_to_hz([m for _, _, m in est_notes])
    dummy_r = np.full(len(ref_hz), 440.0)
    dummy_e = np.full(len(est_hz), 440.0)

    def prf(rh, eh, **kw):
        p, r, f, _ = mir_eval.transcription.precision_recall_f1_overlap(
            ref_iv, rh, est_iv, eh, onset_tolerance=ONSET_TOL,
            pitch_tolerance=PITCH_TOL, **kw)
        return {'p': float(p), 'r': float(r), 'f1': float(f)}

    return {
        'COn':     prf(dummy_r, dummy_e, offset_ratio=None, offset_min_tolerance=1e6),
        'COnP':    prf(ref_hz,  est_hz,  offset_ratio=None, offset_min_tolerance=1e6),
        'COnPOff': prf(ref_hz,  est_hz,  offset_ratio=1e-10, offset_min_tolerance=OFFSET_TOL),
    }


def aggregate(per_verse):
    summ = {}
    for metric in ('COn', 'COnP', 'COnPOff'):
        for sk in ('p', 'r', 'f1'):
            vals = [per_verse[v][metric][sk] for v in per_verse]
            summ[f'{metric}_{sk}'] = {'mean': float(np.mean(vals)), 'std': float(np.std(vals))}
    return summ


# ---------------------------------------------------------------------------
# Plots (grouped bar chart like test_mirst_zeroshot.plot_zeroshot)
# ---------------------------------------------------------------------------

def plot_metrics(summary, n, out_path):
    metrics = ['COn', 'COnP', 'COnPOff']
    keys    = ['p', 'r', 'f1']
    labels  = ['Precision', 'Recall', 'F1']
    colors  = ['#4878CF', '#6ACC65', '#D65F5F']
    bar_w = 0.70 / len(keys)
    x = np.arange(len(metrics))

    fig, ax = plt.subplots(figsize=(9, 5))
    fig.suptitle(f'Score↔Performance Alignment — COn/COnP/COnPOff  '
                 f'(Hakka 勸賭歌, {n} verses)', fontweight='bold', fontsize=12)
    for si, (sk, lbl, col) in enumerate(zip(keys, labels, colors)):
        off = (si - len(keys) / 2 + 0.5) * bar_w
        vals = [summary[f'{m}_{sk}']['mean'] for m in metrics]
        errs = [summary[f'{m}_{sk}']['std']  for m in metrics]
        bars = ax.bar(x + off, vals, bar_w * 0.88, yerr=errs, capsize=3,
                      color=col, edgecolor='#444', linewidth=0.6, alpha=0.9, label=lbl)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.012,
                    f'{v:.3f}', ha='center', va='bottom', fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(metrics, fontsize=12)
    ax.set_ylim(0, 1.12); ax.set_ylabel('Score')
    ax.set_xlabel(f'Metric  (per-verse mean ± std, n={n})')
    ax.grid(axis='y', alpha=0.3); ax.axhline(0, color='black', linewidth=0.5)
    ax.legend(handles=[mpatches.Patch(facecolor=c, edgecolor='#444', label=l)
                       for c, l in zip(colors, labels)], loc='upper right')
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def plot_f1_hist(per_verse, out_path):
    metrics = ['COn', 'COnP', 'COnPOff']
    colors  = ['#4878CF', '#6ACC65', '#D65F5F']
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    bins = np.linspace(0, 1, 11)
    for ax, m, c in zip(axes, metrics, colors):
        vals = [per_verse[v][m]['f1'] for v in per_verse]
        ax.hist(vals, bins=bins, color=c, edgecolor='#333', alpha=0.85)
        ax.axvline(np.mean(vals), color='black', linestyle='--', linewidth=1.2,
                   label=f'mean {np.mean(vals):.3f}')
        ax.set_title(f'{m}  F1', fontweight='bold')
        ax.set_xlabel('F1'); ax.set_xlim(0, 1); ax.legend(fontsize=8)
        ax.grid(axis='y', alpha=0.3)
    axes[0].set_ylabel('number of verses')
    fig.suptitle('Per-verse F1 distribution — alignment COn/COnP/COnPOff',
                 fontweight='bold')
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--limit', type=int, default=None)
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    matches = sorted(glob.glob(os.path.join(ALIGN_DIR, '*_match.txt')))
    if args.limit:
        matches = matches[:args.limit]

    per_verse = {}
    print(f"{'verse':8} {'COn_F1':>7} {'COnP_F1':>8} {'COnPOff_F1':>11}  "
          f"{'#est':>4} {'#ref':>4}")
    for mp in matches:
        stem = os.path.basename(mp)[:-len('_match.txt')]
        fx = os.path.join(ALIGN_DIR, f'{stem}_fmt3x.txt')
        if not os.path.isfile(fx):
            continue
        perf, anchors = parse_match(mp)
        tick2sec = build_tick2sec(anchors)
        ref = aligned_score_notes(fx, tick2sec)
        res = evaluate(perf, ref)
        per_verse[stem] = res
        v = stem.split('verse_')[-1]
        print(f"verse_{v:3} {res['COn']['f1']:7.3f} {res['COnP']['f1']:8.3f} "
              f"{res['COnPOff']['f1']:11.3f}  {len(perf):4d} {len(ref):4d}")

    summary = aggregate(per_verse)
    results = {'per_verse': per_verse, 'aggregate': summary,
               'n_verses': len(per_verse),
               'note': 'estimate=zero-shot transcription, reference=aligned score '
                       '(retimed via alignment anchors). COn/COnP/COnPOff @50ms/50cents.'}
    with open(os.path.join(OUT_DIR, 'alignment_results.json'), 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    plot_metrics(summary, len(per_verse), os.path.join(OUT_DIR, 'alignment_metrics.png'))
    plot_f1_hist(per_verse, os.path.join(OUT_DIR, 'alignment_f1_hist.png'))

    print('\n=== Aggregate (mean ± std over %d verses) ===' % len(per_verse))
    for m in ('COn', 'COnP', 'COnPOff'):
        row = '  '.join(f"{k.upper()}={summary[f'{m}_{k}']['mean']:.3f}±{summary[f'{m}_{k}']['std']:.3f}"
                        for k in ('p', 'r', 'f1'))
        print(f'  {m:8} {row}')
    print(f'\nOutputs in: {OUT_DIR}')


if __name__ == '__main__':
    main()
