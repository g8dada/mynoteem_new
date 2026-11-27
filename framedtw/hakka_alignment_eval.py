"""COn/COnP/COnPOff eval for the frame-DTW alignment (framedtw/).

Mirrors nakamura/ and basic_pitch/ hakka_alignment_eval.py, but framedtw produces
an aligned SCORE directly (no transcription), so:
    estimate  = the basic-pitch transcription  (reused from basic_pitch/hakka_alignment
                /<stem>_match.txt — the SAME estimate basic_pitch's eval uses)
    reference = the frame-DTW warped score      (framedtw_midi/<stem>.mid)
Then mir_eval scores estimate vs reference at the same tolerances.

** COMPARABILITY CAVEAT (read before comparing to basic_pitch's numbers) **
  The nakamura/basic_pitch eval retimes the score by PINNING each matched score note
  to its matched transcription onset, so onset agreement (COn) is partly guaranteed by
  construction. Frame-DTW instead pins the score to the audio posteriorgram, independent
  of the decoded transcription. So these numbers measure genuine agreement between the
  frame-DTW alignment and the note-level transcription — a lower COn here does NOT mean a
  worse alignment; it means the two were derived differently. Treat as its own number,
  not a drop-in comparison to basic_pitch's COn.

Usage:
  # new, per-dataset run (estimate = basic-pitch notes cached by frame_dtw_align.py):
  python hakka_alignment_eval.py --run 261127_expert_real_10songs
  # legacy (reads basic_pitch/hakka_alignment/*_match.txt + flat framedtw_midi/):
  python hakka_alignment_eval.py
Outputs: hakka_alignment_eval/{alignment_results.json, alignment_metrics.png, alignment_f1_hist.png}
         (under runs/<run>/ in new mode)
"""

import argparse
import glob
import json
import os
import sys

import pretty_midi

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS_ROOT = os.path.join(HERE, 'runs')
BP   = '/data/hakka/mynoteem_new/basic_pitch'
sys.path.insert(0, BP)
from hakka_alignment_eval import parse_match, evaluate, aggregate, plot_metrics, plot_f1_hist

BP_ALIGN  = os.path.join(BP, 'hakka_alignment')     # basic-pitch transcription (estimate)
FDTW_MIDI = os.path.join(HERE, 'framedtw_midi')      # frame-DTW warped score (reference)
OUT_DIR   = os.path.join(HERE, 'hakka_alignment_eval')


def aligned_from_midi(path):
    pm = pretty_midi.PrettyMIDI(path)
    return sorted((n.start, n.end, n.pitch) for inst in pm.instruments for n in inst.notes)


def main():
    global FDTW_MIDI, OUT_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default=None,
                    help='Run name -> estimate from runs/<run>/bp_notes, reference from '
                         'runs/<run>/framedtw_midi, outputs under runs/<run>/.')
    args = ap.parse_args()

    bp_notes_dir = None
    if args.run:
        run_dir = os.path.join(RUNS_ROOT, args.run)
        FDTW_MIDI = os.path.join(run_dir, 'framedtw_midi')
        OUT_DIR   = os.path.join(run_dir, 'hakka_alignment_eval')
        bp_notes_dir = os.path.join(run_dir, 'bp_notes')

    os.makedirs(OUT_DIR, exist_ok=True)
    stems = sorted(os.path.basename(f)[:-4] for f in glob.glob(os.path.join(FDTW_MIDI, '*.mid')))

    per_verse = {}
    print(f"{'verse':10}{'COn_F1':>8}{'COnP_F1':>9}{'COnPOff_F1':>11}  {'#est':>4} {'#ref':>4}")
    for stem in stems:
        if bp_notes_dir:                                        # new mode: cached bp note events
            bp = os.path.join(bp_notes_dir, f'{stem}.json')
            if not os.path.isfile(bp):
                continue
            est = [tuple(n) for n in json.load(open(bp))]
        else:                                                   # legacy: Nakamura _match.txt
            mp = os.path.join(BP_ALIGN, f'{stem}_match.txt')
            if not os.path.isfile(mp):
                continue
            est, _ = parse_match(mp)
        ref = aligned_from_midi(os.path.join(FDTW_MIDI, f'{stem}.mid'))  # frame-DTW score
        res = evaluate(est, ref)
        per_verse[stem] = res
        v = stem.split('verse_')[-1]
        print(f"verse_{v:4}{res['COn']['f1']:8.3f}{res['COnP']['f1']:9.3f}"
              f"{res['COnPOff']['f1']:11.3f}  {len(est):4d} {len(ref):4d}")

    summary = aggregate(per_verse)
    results = {'per_verse': per_verse, 'aggregate': summary, 'n_verses': len(per_verse),
               'note': 'estimate=basic-pitch transcription, reference=frame-DTW warped score. '
                       'NOT a drop-in comparison to basic_pitch COn (which pins the score to the '
                       'transcription onsets); frame-DTW pins to the posteriorgram instead.'}
    with open(os.path.join(OUT_DIR, 'alignment_results.json'), 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    plot_metrics(summary, len(per_verse), os.path.join(OUT_DIR, 'alignment_metrics.png'))
    plot_f1_hist(per_verse, os.path.join(OUT_DIR, 'alignment_f1_hist.png'))

    print(f'\n=== Aggregate (mean ± std over {len(per_verse)} verses) ===')
    for m in ('COn', 'COnP', 'COnPOff'):
        s = summary
        print(f"  {m:8} P={s[f'{m}_p']['mean']:.3f}  R={s[f'{m}_r']['mean']:.3f}  "
              f"F1={s[f'{m}_f1']['mean']:.3f}±{s[f'{m}_f1']['std']:.3f}")
    print(f'\nOutputs in: {OUT_DIR}')


if __name__ == '__main__':
    main()
