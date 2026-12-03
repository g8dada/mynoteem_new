"""Objective E-step validity check: does the DTW alignment beat the unaligned-score floor,
and is basic-pitch a better E-step source than the model?

Scores four label sets against MIR-ST500 GT (mir_eval COn / COnP / COnPOff P/R/F1 @ 50 ms),
all aggregated over the SAME set of songs (present in every series + GT) for a fair comparison:

    1. Floor (unaligned score)  = epoch00_unaligned  (raw MIDI, NO DTW) -> the baseline to beat
    2. Model E-step             = epoch01 of the OnsetsAndFrames run     (model drives the DTW)
    3. Basic-pitch E-step       = epoch01 of the basic-pitch run         (approach B)
    4. ZeroShot (AST)           = cached EffNetb0 zero-shot transcription (reference upper-ish bound)

The decisive reads:
  * COn F1 (onset timing). If (2)/(3) <= (1), the warp buys nothing -> E-step invalid/no-op.
    If (3) > (1) > (2), basic-pitch alignment helps where the model's hurt.
  * COnP vs COn gap. A big drop means the SCORE pitches disagree with the sung GT (content
    limit, not alignment) -> ceiling is set by score-vs-performance mismatch, not the DTW.

Usage:
    python estep_compare.py \
        --model-run runs/261128_estep_model --bp-run runs/261128_estep_bp \
        --out runs/261128_estep_compare [--epoch epoch01]
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_adapter import evaluate_all, aggregate, load_zs_from_cache, GT_JSON, ZS_CACHE_JSON
from test_estep_only import labels_to_song_pred

_METRICS = ['COn', 'COnP', 'COnPOff']
_METRIC_DESC = {'COn': 'onset ≤50ms', 'COnP': 'onset+pitch', 'COnPOff': 'onset+pitch+offset'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-run', default='runs/261128_estep_model')
    ap.add_argument('--bp-run', default='runs/261128_estep_bp')
    ap.add_argument('--epoch', default='epoch01', help='aligned epoch tag to score (default epoch01)')
    ap.add_argument('--out', default='runs/261128_estep_compare')
    ap.add_argument('--gt', default=GT_JSON)
    ap.add_argument('--zs-json', default=ZS_CACHE_JSON)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    gt = json.load(open(args.gt))
    model_labels = json.load(open(os.path.join(args.model_run, 'estep_labels.json')))
    bp_labels = json.load(open(os.path.join(args.bp_run, 'estep_labels.json')))

    # Four series: name -> {sid: [(on_abs, off_abs, midi), ...]}
    series = {
        'Floor (unaligned score)': labels_to_song_pred(model_labels['epoch00_unaligned']),
        'Model E-step':            labels_to_song_pred(model_labels[args.epoch]),
        'Basic-pitch E-step':      labels_to_song_pred(bp_labels[args.epoch]),
        'ZeroShot (AST)':          load_zs_from_cache(args.zs_json),
    }
    per = {name: evaluate_all(pred, gt) for name, pred in series.items()}
    common = sorted(set.intersection(*[set(p) for p in per.values()]), key=int)
    summ = {name: aggregate({s: per[name][s] for s in common}) for name in per}
    n = len(common)

    # ── Numeric table ──
    print(f'\n=== E-step comparison vs MIR-ST500 GT — {n} songs scored by ALL series ===')
    print(f'{"Series":<26}' + ''.join(f'{m+" F1":>12}' for m in _METRICS))
    print('-' * 62)
    for name in series:
        print(f'{name:<26}' + ''.join(f'{summ[name][f"{m}_f1"]["mean"]:>12.4f}' for m in _METRICS))
    floor = summ['Floor (unaligned score)']
    print('\n-- what the warp buys over the unaligned floor (COn F1 delta) --')
    for name in ('Model E-step', 'Basic-pitch E-step'):
        d = summ[name]['COn_f1']['mean'] - floor['COn_f1']['mean']
        print(f'  {name:<22} {d:+.4f}   ({"HELPS" if d > 0 else "HURTS/no-op"})')

    # ── Chart 1: F1 across metrics, 4 series ──
    colors = {'Floor (unaligned score)': '#9aa0a6', 'Model E-step': '#D65F5F',
              'Basic-pitch E-step': '#4878CF', 'ZeroShot (AST)': '#6ACC65'}
    names = list(series.keys())
    x = np.arange(len(_METRICS)); bw = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(12, 5.5))
    for i, name in enumerate(names):
        vals = [summ[name][f'{m}_f1']['mean'] for m in _METRICS]
        errs = [summ[name][f'{m}_f1']['std'] for m in _METRICS]
        off = (i - len(names) / 2 + 0.5) * bw
        bars = ax.bar(x + off, vals, bw * 0.9, yerr=errs, capsize=3, color=colors[name],
                      edgecolor='#333', linewidth=0.6, label=name)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.008, f'{v:.3f}',
                    ha='center', va='bottom', fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([f'{m}\n({_METRIC_DESC[m]})' for m in _METRICS], fontsize=10)
    ax.set_ylabel('F1 (per-song mean ± std)', fontsize=11)
    ax.set_ylim(0, 1.0)
    ax.set_title(f'Is the E-step valid? Pseudo-label vs GT — MIR-ST500 ({n} songs)\n'
                 f'floor = unaligned score; bars above floor = the DTW warp helped',
                 fontweight='bold', fontsize=12)
    ax.grid(axis='y', alpha=0.3)
    ax.legend(fontsize=9, loc='upper right')
    plt.tight_layout()
    p1 = os.path.join(args.out, 'estep_validity_f1.png')
    plt.savefig(p1, dpi=150, bbox_inches='tight'); plt.close(fig)
    print(f'\nSaved: {p1}')

    # ── Chart 2: COn (onset-timing) P/R/F1, the alignment-sensitive metric ──
    fig, ax = plt.subplots(figsize=(11, 5))
    sk = ['p', 'r', 'f1']; sklab = ['Precision', 'Recall', 'F1']
    x2 = np.arange(len(sk)); bw2 = 0.8 / len(names)
    for i, name in enumerate(names):
        vals = [summ[name][f'COn_{k}']['mean'] for k in sk]
        off = (i - len(names) / 2 + 0.5) * bw2
        bars = ax.bar(x2 + off, vals, bw2 * 0.9, color=colors[name], edgecolor='#333',
                      linewidth=0.6, label=name)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.008, f'{v:.3f}',
                    ha='center', va='bottom', fontsize=8)
    ax.set_xticks(x2); ax.set_xticklabels(sklab, fontsize=11)
    ax.set_ylabel('Score (per-song mean)', fontsize=11); ax.set_ylim(0, 1.0)
    ax.set_title(f'Onset timing (COn @ 50 ms) P/R/F1 — the alignment-sensitive metric ({n} songs)',
                 fontweight='bold', fontsize=12)
    ax.grid(axis='y', alpha=0.3); ax.legend(fontsize=9, loc='upper right')
    plt.tight_layout()
    p2 = os.path.join(args.out, 'estep_onset_prf.png')
    plt.savefig(p2, dpi=150, bbox_inches='tight'); plt.close(fig)
    print(f'Saved: {p2}')

    out_json = os.path.join(args.out, 'estep_compare.json')
    json.dump({'n_songs_common': n, 'epoch': args.epoch,
               'summary': {name: summ[name] for name in series}},
              open(out_json, 'w'), indent=2)
    print(f'Saved: {out_json}')


if __name__ == '__main__':
    main()
