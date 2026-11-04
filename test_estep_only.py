"""Evaluate train_estep_only.py's final-epoch pseudo-labels against MIR-ST500 GT.

Companion to test_adapter.py, same evaluation and chart style. Two SERIES side by side per metric,
both scored against the GT with mir_eval (COn / COnP / COnPOff P/R/F1 at 50 ms):

    Series 1 = the pseudo-labels from the LAST epoch of train_estep_only.py
    Series 2 = the cached ZeroShot EffNetb0 transcription (mirst_zeroshot_results.json)

so you can read whether the E-step pseudo-labels beat the model's own zero-shot transcription.

Inputs:
    <run>/estep_labels.json  (written by train_estep_only.py, save_labels_json=True)
        { epoch_tag: { seg_key: [[onset_s, offset_s, midi], ...] } }   # segment-relative seconds
    ZeroShot cache: /data/hakka/mynoteem_new/test_zeroshot/mirst_zeroshot_results.json  (ZS_CACHE_JSON)
    GT:             /data/hakka/singing_transcription_ICASSP2021/MIR-ST500_20210206/MIR-ST500_corrected.json

Outputs (next to estep_labels.json):
    estep_metrics.png   — grouped P/R/F1 bars per metric: pseudo-label (last epoch) vs ZeroShot
    estep_results.json  — summary + per-song scores for both series (and every epoch's F1)

Usage:
    python test_estep_only.py --run-dir estep_only-261028-...-adapter_True
    python test_estep_only.py --labels /path/to/estep_labels.json [--epoch epoch05] [--zs-json PATH]
"""
import argparse
import json
import os
import re
import sys
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# Reuse the EXACT evaluation + GT path + zero-shot cache loader from test_adapter so scoring is identical.
from test_adapter import evaluate_all, aggregate, load_zs_from_cache, GT_JSON, ZS_CACHE_JSON, SEGMENT_HOP

RUNS_ROOT = '/data/hakka/mynoteem_new/runs'
_SEG_RE = re.compile(r'^mirst_(\d+)_seg(\d+)$')
_METRICS = ['COn', 'COnP', 'COnPOff']


def labels_to_song_pred(epoch_dict):
    """{seg_key: [[on_rel, off_rel, midi]]} -> {sid: [(on_abs, off_abs, midi)]} (song-absolute)."""
    song_pred = defaultdict(list)
    for seg_key, notes in epoch_dict.items():
        m = _SEG_RE.match(seg_key)
        if m is None:
            continue
        sid = m.group(1)
        seg_offset = int(m.group(2)) * SEGMENT_HOP
        for on, off, midi in notes:
            song_pred[sid].append((round(on + seg_offset, 6), round(off + seg_offset, 6), int(midi)))
    for sid in song_pred:
        song_pred[sid].sort()
    return song_pred


def plot_comparison(summary_a, summary_b, n_songs, label_a, label_b, out_path):
    """test_adapter-style grouped bars, two series per metric (series A solid, series B hatched)."""
    score_keys   = ['p', 'r', 'f1']
    score_labels = ['Precision', 'Recall', 'F1']
    base_colors  = ['#4878CF', '#6ACC65', '#D65F5F']   # series A (pseudo-label, last epoch)
    light_colors = ['#9BBEE8', '#ABDFAA', '#EFA3A3']   # series B (ZeroShot)

    n_metrics, n_scores, n_models = len(_METRICS), len(score_keys), 2
    group_w = 0.80
    bar_w   = group_w / (n_scores * n_models)
    x = np.arange(n_metrics)

    fig, ax = plt.subplots(figsize=(13, 5))
    fig.suptitle(
        f'E-step pseudo-labels ({label_a}) vs {label_b} — MIR-ST500 ({n_songs} songs)',
        fontweight='bold', fontsize=13,
    )

    for si, (sk, base_c, light_c) in enumerate(zip(score_keys, base_colors, light_colors)):
        for mi, (summ, hatch, color) in enumerate(
                zip([summary_a, summary_b], ['', '//'], [base_c, light_c])):
            col_idx = si * n_models + mi
            n_cols  = n_scores * n_models
            offset  = (col_idx - n_cols / 2 + 0.5) * bar_w
            vals = [summ[f'{m}_{sk}']['mean'] for m in _METRICS]
            errs = [summ[f'{m}_{sk}']['std']  for m in _METRICS]
            bars = ax.bar(x + offset, vals, bar_w * 0.88, yerr=errs, capsize=3,
                          color=color, hatch=hatch, edgecolor='#444444', linewidth=0.6, alpha=0.90)
            for bar, v in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 0.012,
                        f'{v:.3f}', ha='center', va='bottom', fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels(_METRICS, fontsize=12)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel('Score', fontsize=11)
    ax.set_xlabel(f'Metric  (per-song average ± std, n={n_songs} songs)', fontsize=10)
    ax.grid(axis='y', alpha=0.3)
    ax.axhline(0, color='black', linewidth=0.5)

    legend_handles = []
    for slabel, base_c, light_c in zip(score_labels, base_colors, light_colors):
        legend_handles.append(mpatches.Patch(facecolor=base_c,  edgecolor='#444', label=f'{label_a} {slabel}'))
        legend_handles.append(mpatches.Patch(facecolor=light_c, edgecolor='#444', hatch='//', label=f'{label_b} {slabel}'))
    ax.legend(handles=legend_handles, ncol=3, fontsize=8.5, loc='upper right', framealpha=0.85)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved: {out_path}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--labels', default=None, help='Path to estep_labels.json (overrides --run-dir)')
    parser.add_argument('--run-dir', default=os.environ.get('RUN_DIR'),
                        help='Run dir name under runs/ (reads runs/<name>/estep_labels.json)')
    parser.add_argument('--epoch', default=None,
                        help='Epoch tag to evaluate (e.g. epoch05); default = last epoch present')
    parser.add_argument('--gt', default=GT_JSON, help='Path to the corrected GT JSON')
    parser.add_argument('--zs-json', default=ZS_CACHE_JSON,
                        help='Path to the cached ZeroShot results JSON (series 2)')
    args = parser.parse_args()

    if args.labels:
        labels_path = args.labels
    elif args.run_dir:
        labels_path = os.path.join(RUNS_ROOT, args.run_dir, 'estep_labels.json')
    else:
        parser.error('provide --labels PATH, or --run-dir NAME, or set RUN_DIR')
    out_dir = os.path.dirname(os.path.abspath(labels_path))

    print(f'Loading labels: {labels_path}')
    with open(labels_path) as f:
        epoch_labels = json.load(f)
    print(f'Loading GT:     {args.gt}')
    with open(args.gt) as f:
        gt_data = json.load(f)

    epochs_sorted = sorted(epoch_labels.keys())
    chosen = args.epoch if args.epoch else epochs_sorted[-1]
    if chosen not in epoch_labels:
        parser.error(f'epoch {chosen!r} not in labels (have {epochs_sorted})')
    print(f'Epochs present: {epochs_sorted}  ->  evaluating LAST epoch: {chosen}')

    # ── Series 1: pseudo-labels (chosen epoch) scored vs GT ──
    per_song_pred = evaluate_all(labels_to_song_pred(epoch_labels[chosen]), gt_data)   # sids in pred ∩ GT

    # ── Series 2: cached ZeroShot predictions scored vs GT ──
    print(f'Loading ZeroShot cache: {args.zs_json}')
    zs_pred = load_zs_from_cache(args.zs_json)
    per_song_zs = evaluate_all(zs_pred, gt_data)

    # Fair comparison: aggregate both over the songs scored by BOTH series (and present in GT).
    sids = sorted(set(per_song_pred) & set(per_song_zs), key=int)
    summary_pred = aggregate({s: per_song_pred[s] for s in sids})
    summary_zs   = aggregate({s: per_song_zs[s]   for s in sids})
    n_songs = len(sids)

    # ── Print ──
    print(f'\n=== {chosen} pseudo-labels vs ZeroShot ({n_songs} songs in common) ===')
    print(f'{"Metric":<10} {"Series":<16} {"P":>7} {"R":>7} {"F1":>7}')
    print('-' * 50)
    for metric in _METRICS:
        for tag, summ in ((f'{chosen}', summary_pred), ('ZeroShot', summary_zs)):
            print(f'{metric:<10} {tag:<16} '
                  f'{summ[f"{metric}_p"]["mean"]:>7.4f} {summ[f"{metric}_r"]["mean"]:>7.4f} '
                  f'{summ[f"{metric}_f1"]["mean"]:>7.4f}')
        print()

    # ── Also score every epoch vs GT (trajectory) over the same common songs, for the JSON record ──
    per_epoch_summary = {}
    for tag in epochs_sorted:
        ps = evaluate_all(labels_to_song_pred(epoch_labels[tag]), gt_data)
        per_epoch_summary[tag] = aggregate({s: ps[s] for s in sids if s in ps})
        
    result_dir = os.path.join(out_dir, "test_results_" + chosen)
    os.makedirs(result_dir, exist_ok=True)
    out_json = os.path.join(result_dir, 'estep_results.json')
    with open(out_json, 'w') as f:
        json.dump({
            'n_songs_common': n_songs,
            'evaluated_epoch': chosen,
            'summary_pred': summary_pred,
            'summary_zeroshot': summary_zs,
            'per_song_pred': {s: per_song_pred[s] for s in sids},
            'per_song_zeroshot': {s: per_song_zs[s] for s in sids},
            'summary_per_epoch': per_epoch_summary,
        }, f, indent=2)
    print(f'Saved: {out_json}')

    plot_comparison(summary_pred, summary_zs, n_songs, chosen, 'ZeroShot',
                    os.path.join(result_dir, 'estep_metrics.png'))


if __name__ == '__main__':
    main()
