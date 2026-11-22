"""Overlay visualization: transcription (estimate) vs retimed score (reference)
on ONE grid — exactly the two note lists the COn/COnP/COnPOff metrics compare.

One PNG per verse, with the three metrics stacked as three rows sharing the audio
clock, so you see the same notes get stricter left→right (COn → COnP → COnPOff):
green turns red/grey as pitch, then offset, criteria are added.

Built with the IDENTICAL functions hakka_alignment_eval.py uses (verified: the P/R/F1
printed here equals alignment_results.json), so the picture *is* the metric:
    reference = retimed score (fmt3x notes in audio-seconds via matched tick->sec anchors) -> OUTLINE bars
    estimate  = model transcription (octave-normalized MIDI)                               -> FILLED bars
    green = matched (TP) · red = extra transcription (FP) · grey = missing score (FN)
    Precision = TP/#transcription (filled) · Recall = TP/#score (outlines)

Usage:
    python hakka_metric_overlay_viz.py [--limit N]
      [--metrics COn COnP COnPOff]   # which rows (default all three)

Outputs:
    hakka_metric_viz/<SONG>_verse_NN.png   (one file per verse, 3 rows)
"""

import argparse
import glob
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import mir_eval

from viz_common import setup_cjk_font
from hakka_alignment_eval import (
    ALIGN_DIR, ONSET_TOL, OFFSET_TOL, PITCH_TOL,
    parse_match, build_tick2sec, aligned_score_notes, _midi_to_hz,
)

setup_cjk_font()
HERE    = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, 'hakka_metric_viz')

C_TP, C_FP, C_FN = '#2ca02c', '#d62728', '#8c8c8c'   # matched / extra / missing

_METRIC_KW = {   # same tolerances as hakka_alignment_eval.evaluate
    'COn':     dict(pitch_agnostic=True,  offset_ratio=None),
    'COnP':    dict(pitch_agnostic=False, offset_ratio=None),
    'COnPOff': dict(pitch_agnostic=False, offset_ratio=1e-10, offset_min_tolerance=OFFSET_TOL),
}


def _intervals_pitches(notes, pitch_agnostic):
    iv = np.array([[o, max(f, o + 1e-3)] for o, f, _ in notes], dtype=float)
    hz = np.full(len(notes), 440.0) if pitch_agnostic else _midi_to_hz([m for *_, m in notes])
    return iv, hz


def match_for_metric(ref, est, metric):
    """(matched_ref_idx, matched_est_idx) under the metric's rules."""
    if not ref or not est:
        return set(), set()
    kw = dict(_METRIC_KW[metric])
    pa = kw.pop('pitch_agnostic')
    ref_iv, ref_hz = _intervals_pitches(ref, pa)
    est_iv, est_hz = _intervals_pitches(est, pa)
    matches = mir_eval.transcription.match_notes(
        ref_iv, ref_hz, est_iv, est_hz,
        onset_tolerance=ONSET_TOL, pitch_tolerance=PITCH_TOL, **kw)
    return {r for r, _ in matches}, {e for _, e in matches}


def _draw_panel(ax, ref, est, metric, ylim, xlim):
    m_ref, m_est = match_for_metric(ref, est, metric)
    tp, fp, fn = len(m_est), len(est) - len(m_est), len(ref) - len(m_ref)
    p = tp / len(est) if est else 0.0
    r = tp / len(ref) if ref else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0

    for i, (o, f, m) in enumerate(ref):          # retimed score -> outline
        ax.barh(m, max(f - o, 0.05), left=o, height=0.85, fill=False,
                edgecolor=(C_TP if i in m_ref else C_FN), linewidth=1.2,
                linestyle='-' if i in m_ref else '--')
    for j, (o, f, m) in enumerate(est):          # transcription -> filled
        ax.barh(m, max(f - o, 0.05), left=o, height=0.42,
                color=(C_TP if j in m_est else C_FP), alpha=0.8)

    ax.set_title(f'{metric}:  P={p:.3f}  R={r:.3f}  F1={f1:.3f}   '
                 f'|  TP={tp} · FP(extra)={fp} · FN(missing)={fn}',
                 loc='left', fontsize=9, fontweight='bold')
    ax.set_ylim(*ylim); ax.set_xlim(*xlim)
    ax.set_ylabel('MIDI pitch'); ax.grid(axis='y', alpha=0.25)


def visualize(stem, match_path, fmt3x_path, metrics, out_path):
    est, anchors = parse_match(match_path)
    ref = aligned_score_notes(fmt3x_path, build_tick2sec(anchors))

    allp = [m for *_, m in ref] + [m for *_, m in est]
    allt = [o for o, _, _ in ref + est] + [f for _, f, _ in ref + est]
    ylim = (min(allp) - 2, max(allp) + 2) if allp else (48, 84)
    xlim = (min(allt) - 0.5, max(allt) + 0.5) if allt else (0, 30)

    fig, axes = plt.subplots(len(metrics), 1, figsize=(15, 3.3 * len(metrics)),
                             sharex=True, squeeze=False)
    axes = axes[:, 0]
    fig.suptitle(
        f'{stem} — transcription (filled) vs retimed score (outline), one audio-clock grid\n'
        f'rows = {" → ".join(metrics)} (criterion tightens; green=TP, red=extra FP, grey=missing FN)',
        fontweight='bold', fontsize=11)
    for ax, metric in zip(axes, metrics):
        _draw_panel(ax, ref, est, metric, ylim, xlim)
    axes[-1].set_xlabel('time (s) — audio clock (both note sets)')
    axes[0].legend(handles=[
        Patch(facecolor='none', edgecolor=C_TP, label='score matched (TP)'),
        Patch(facecolor=C_TP, label='transcription matched (TP)'),
        Patch(facecolor=C_FP, label='transcription extra (FP)'),
        Patch(facecolor='none', edgecolor=C_FN, linestyle='--', label='score missing (FN)'),
    ], loc='upper right', fontsize=8, ncol=2)

    plt.tight_layout()
    plt.savefig(out_path, dpi=110, bbox_inches='tight')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--metrics', nargs='+', default=['COn', 'COnP', 'COnPOff'],
                    choices=['COn', 'COnP', 'COnPOff'])
    ap.add_argument('--limit', type=int, default=None)
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    matches = sorted(glob.glob(os.path.join(ALIGN_DIR, '*_match.txt')))
    if args.limit:
        matches = matches[:args.limit]

    print(f'Overlay viz for {len(matches)} verses — rows: {", ".join(args.metrics)}')
    for mp in matches:
        stem = os.path.basename(mp)[:-len('_match.txt')]
        fx = os.path.join(ALIGN_DIR, f'{stem}_fmt3x.txt')
        if not os.path.isfile(fx):
            continue
        visualize(stem, mp, fx, args.metrics, os.path.join(OUT_DIR, f'{stem}.png'))
        print(f'  {stem}')
    print(f'\nDone. PNGs in: {OUT_DIR}')


if __name__ == '__main__':
    main()
