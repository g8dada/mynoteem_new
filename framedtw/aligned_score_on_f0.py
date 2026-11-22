"""Validation viz: the alignment's ADJUSTED score timestamps, overlaid on the
sung f0 contour (cleaner than CQT for reading note-on-melody alignment).

The check: does this method's retimed score land on the sung melody? The f0 line
(pyin) is the sung pitch over time; each aligned score note (cyan bar, shifted -12
into the sung octave) should sit on the line where it's drawn if the alignment is good.

Self-contained + dir-aware — drop it in nakamura/ basic_pitch/ framedtw/:
  * nakamura / basic_pitch : adjusted score = Nakamura matcher's retimed score
    (from hakka_alignment/<stem>_{match,fmt3x}.txt).
  * framedtw               : adjusted score = DTW-warped score (framedtw_midi/<stem>.mid).

Usage:  python aligned_score_on_f0.py [--limit N]
Output: aligned_on_f0/<stem>.png
"""

import argparse
import glob
import os
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch
import numpy as np
import librosa
import soundfile as sf
import pretty_midi

for _p in ['/opt/conda/lib/python3.10/site-packages/static/fonts/GoNotoCurrent-Regular.ttf']:
    if os.path.isfile(_p):
        font_manager.fontManager.addfont(_p)
        matplotlib.rcParams['font.sans-serif'] = [font_manager.FontProperties(fname=_p).get_name(), 'DejaVu Sans']
        matplotlib.rcParams['axes.unicode_minus'] = False
        break

SONG      = '1_33-2HL-212B勸賭歌'
AUDIO_DIR = f'/data/hakka/data_prep/wav_sentence/{SONG}'
HERE      = os.path.dirname(os.path.abspath(__file__))
ALIGN_DIR = os.path.join(HERE, 'hakka_alignment')
FDTW_DIR  = os.path.join(HERE, 'framedtw_midi')
OUT_DIR   = os.path.join(HERE, 'aligned_on_f0')

F0_SR, HOP = 16000, 160
FMIN, FMAX = librosa.note_to_hz('C2'), librosa.note_to_hz('C6')
YLO, YHI = 48, 84

STEP2SEMI = {'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}
_NOTE_RE  = re.compile(r'^([A-G])(b+|#+)?(-?\d+)$')


def sitch_to_midi(s):
    m = _NOTE_RE.match(s)
    return None if not m else 12 * (int(m.group(3)) + 1) + STEP2SEMI[m.group(1)] + \
        (m.group(2) or '').count('#') - (m.group(2) or '').count('b')


def _parse_match_anchors(path):
    anchors = []
    for ln in open(path):
        if ln.startswith('/'):
            continue
        c = ln.split()
        if len(c) >= 11 and c[9] != '*' and c[8].lstrip('-').isdigit() and int(c[8]) >= 0:
            anchors.append((int(c[8]), float(c[1])))
    return anchors


def _parse_fmt3x(path):
    out = []
    for ln in open(path):
        if ln.startswith('//'):
            continue
        c = ln.rstrip('\n').split('\t')
        if len(c) < 8 or not c[0].lstrip('-').isdigit() or c[6] != 'chord':
            continue
        tick, dur = int(c[0]), int(c[7])
        pit = next((sitch_to_midi(t) for t in c if _NOTE_RE.match(t)), None)
        if pit is not None:
            out.append((tick, dur, pit))
    return out


def _tick2sec(anchors):
    if len(anchors) < 2:
        return lambda tk: tk / 10080.0
    by = {}
    for tk, s in anchors:
        by.setdefault(tk, []).append(s)
    xs = np.array(sorted(by)); ys = np.array([np.mean(by[t]) for t in sorted(by)])
    return lambda tk: float(np.interp(tk, xs, ys))


def retimed_from_match(stem):
    t2s = _tick2sec(_parse_match_anchors(os.path.join(ALIGN_DIR, f'{stem}_match.txt')))
    out = []
    for tick, dur, pit in _parse_fmt3x(os.path.join(ALIGN_DIR, f'{stem}_fmt3x.txt')):
        on, off = t2s(tick), t2s(tick + dur)
        out.append((on, max(off, on + 1e-3), pit))
    return out


def aligned_from_midi(stem):
    pm = pretty_midi.PrettyMIDI(os.path.join(FDTW_DIR, f'{stem}.mid'))
    return sorted((n.start, n.end, n.pitch) for inst in pm.instruments for n in inst.notes)


def get_aligned(stem):
    return retimed_from_match(stem) if os.path.isdir(ALIGN_DIR) else aligned_from_midi(stem)


def visualize(stem, source_label, out_path):
    verse = stem[len(SONG) + 1:]
    audio, sr = sf.read(os.path.join(AUDIO_DIR, f'{verse}.wav'), dtype='float32')
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != F0_SR:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=F0_SR)
    dur = len(audio) / F0_SR

    f0, vflag, _ = librosa.pyin(audio, sr=F0_SR, fmin=float(FMIN), fmax=float(FMAX), hop_length=HOP)
    t = librosa.times_like(f0, sr=F0_SR, hop_length=HOP)
    f0m = librosa.hz_to_midi(f0); f0m[~vflag] = np.nan

    notes = get_aligned(stem)

    fig, ax = plt.subplots(figsize=(15, 6))
    fig.suptitle(f'{stem} — adjusted score timestamps on the sung f0\n'
                 f'({source_label}; cyan = aligned score note shifted -12; on the line = aligned)',
                 fontweight='bold', fontsize=11)
    for on, off, pit in notes:                     # aligned score, filled so the line reads through
        ax.add_patch(plt.Rectangle((on, pit - 12 - 0.4), max(off - on, 0.05), 0.8,
                                   color='#39d0ff', alpha=0.35))
    ax.plot(t, f0m, color='#111111', linewidth=1.4, label='sung f0 (pyin)')
    ax.set_ylim(YLO, YHI); ax.set_xlim(0, dur)
    ax.set_xlabel('time (s)'); ax.set_ylabel('MIDI pitch')
    ax.grid(axis='y', alpha=0.25)
    ax.legend(handles=[
        plt.Line2D([0], [0], color='#111111', lw=1.4, label='sung f0 (pyin)'),
        Patch(facecolor='#39d0ff', alpha=0.35, label='aligned score note (−12 octave)'),
    ], loc='upper right', fontsize=9)
    plt.savefig(out_path, dpi=120, bbox_inches='tight')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=None)
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)

    if os.path.isdir(ALIGN_DIR):
        stems = sorted(os.path.basename(f)[:-len('_match.txt')]
                       for f in glob.glob(os.path.join(ALIGN_DIR, '*_match.txt')))
        label = 'Nakamura-matcher retimed score'
    else:
        stems = sorted(os.path.basename(f)[:-4] for f in glob.glob(os.path.join(FDTW_DIR, '*.mid')))
        label = 'frame-DTW warped score'
    if args.limit:
        stems = stems[:args.limit]

    print(f'f0 + adjusted score for {len(stems)} verses  [{label}]')
    for stem in stems:
        visualize(stem, label, os.path.join(OUT_DIR, f'{stem}.png'))
        print(f'  {stem}')
    print(f'\nDone. PNGs in: {OUT_DIR}')


if __name__ == '__main__':
    main()
