"""Validation viz: the alignment's ADJUSTED score timestamps, overlaid on the
sung f0 contour (cleaner than CQT for reading note-on-melody alignment).

The check: does this method's retimed score land on the sung melody? The f0 line
(pyin) is the sung pitch over time; each aligned score note (cyan bar, shifted -12
into the sung octave) should sit on the line where it's drawn if the alignment is good.

Self-contained + dir-aware — drop it in nakamura/ basic_pitch/ framedtw/:
  * nakamura / basic_pitch : adjusted score = Nakamura matcher's retimed score
    (from hakka_alignment/<stem>_{match,fmt3x}.txt).
  * framedtw               : adjusted score = DTW-warped score (framedtw_midi/<stem>.mid).

Usage:
  # new, per-dataset run (reads runs/<run>/framedtw_midi, audio from --audio-root):
  python aligned_score_on_f0.py --run 261127_expert_real_10songs \
      --audio-root /data/hakka/mynoteem_new/hakka/data/wav_sentence_first_10_songs [--limit N]
  # legacy (same dir as the script):
  python aligned_score_on_f0.py [--limit N]
Output: aligned_on_f0/<stem>.png  (under runs/<run>/ in new mode)
"""

import argparse
import glob
import json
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
RUNS_ROOT = os.path.join(HERE, 'runs')
ALIGN_DIR = os.path.join(HERE, 'hakka_alignment')
FDTW_DIR  = os.path.join(HERE, 'framedtw_midi')
OUT_DIR   = os.path.join(HERE, 'aligned_on_f0')

F0_SR, HOP = 16000, 160
FMIN, FMAX = librosa.note_to_hz('C2'), librosa.note_to_hz('C6')
YLO, YHI = 48, 84

STEP2SEMI = {'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}
_NOTE_RE  = re.compile(r'^([A-G])(b+|#+)?(-?\d+)$')
_VERSE_RE = re.compile(r'_verse_\d+$')
AUDIO_ROOT = None       # set in main() for new (--run) mode; None => legacy <SONG>/<verse> layout
XML_DIR    = None       # set in main() from the run manifest; None => no lyrics drawn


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
    # Insertion order preserved (NOT sorted) so note i == score note i == lyric i:
    # frame_dtw_align.py writes the MIDI in score order.
    pm = pretty_midi.PrettyMIDI(os.path.join(FDTW_DIR, f'{stem}.mid'))
    return [(n.start, n.end, n.pitch) for inst in pm.instruments for n in inst.notes]


def get_aligned(stem):
    return retimed_from_match(stem) if os.path.isdir(ALIGN_DIR) else aligned_from_midi(stem)


def parse_lyrics_xml(xml_path):
    """Lyrics in score order (ties stripped, grace notes skipped) — 1:1 by index with
    the MIDI note order written by frame_dtw_align.py. [] if no xml / music21 fails."""
    if not xml_path or not os.path.isfile(xml_path):
        return []
    try:
        import music21
        s = music21.converter.parse(xml_path).stripTies()
        return [(n.lyric or None) for n in s.flatten().notes if not n.duration.isGrace]
    except Exception:
        return []


def stem_to_wav(stem):
    """New mode: <audio_root>/<SONG>/<verse>.wav. Legacy: <AUDIO_DIR>/<verse>.wav."""
    if AUDIO_ROOT is not None:
        song = _VERSE_RE.sub('', stem)
        verse = stem[len(song) + 1:]
        return os.path.join(AUDIO_ROOT, song, f'{verse}.wav')
    return os.path.join(AUDIO_DIR, f'{stem[len(SONG) + 1:]}.wav')


def visualize(stem, source_label, out_path):
    audio, sr = sf.read(stem_to_wav(stem), dtype='float32')
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != F0_SR:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=F0_SR)
    dur = len(audio) / F0_SR

    f0, vflag, _ = librosa.pyin(audio, sr=F0_SR, fmin=float(FMIN), fmax=float(FMAX), hop_length=HOP)
    t = librosa.times_like(f0, sr=F0_SR, hop_length=HOP)
    f0m = librosa.hz_to_midi(f0); f0m[~vflag] = np.nan

    notes = get_aligned(stem)
    lyrics = parse_lyrics_xml(os.path.join(XML_DIR, f'{stem}.xml')) if XML_DIR else []

    fig, ax = plt.subplots(figsize=(15, 6))
    fig.suptitle(f'{stem} — adjusted score timestamps on the sung f0\n'
                 f'({source_label}; cyan = aligned score note shifted -12; on the line = aligned)',
                 fontweight='bold', fontsize=11)
    for i, (on, off, pit) in enumerate(notes):     # aligned score, filled so the line reads through
        w = max(off - on, 0.05)
        ax.add_patch(plt.Rectangle((on, pit - 12 - 0.4), w, 0.8, color='#39d0ff', alpha=0.35))
        lyr = lyrics[i] if i < len(lyrics) else None
        if lyr:
            ax.text(on + w / 2, pit - 12 + 0.6, lyr, fontsize=7, ha='center',
                    va='bottom', color='#0b5f73', clip_on=True)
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
    global ALIGN_DIR, FDTW_DIR, OUT_DIR, AUDIO_ROOT, XML_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default=None,
                    help='Run name -> read runs/<run>/framedtw_midi, write runs/<run>/aligned_on_f0.')
    ap.add_argument('--audio-root', default=None,
                    help='Dir of <SONG>/<verse>.wav (required with --run).')
    ap.add_argument('--xml-dir', default=None,
                    help='Dir of <stem>.xml for lyrics (defaults to the run manifest xml_dir).')
    ap.add_argument('--limit', type=int, default=None)
    args = ap.parse_args()

    if args.run:
        if not args.audio_root:
            ap.error('--audio-root is required with --run.')
        run_dir = os.path.join(RUNS_ROOT, args.run)
        ALIGN_DIR = os.path.join(run_dir, '__none__')   # force the frame-DTW branch below
        FDTW_DIR  = os.path.join(run_dir, 'framedtw_midi')
        OUT_DIR   = os.path.join(run_dir, 'aligned_on_f0')
        AUDIO_ROOT = os.path.abspath(args.audio_root)
        XML_DIR = args.xml_dir
        if XML_DIR is None:                             # fall back to the dir recorded at align time
            mf = os.path.join(run_dir, 'manifest.json')
            if os.path.isfile(mf):
                XML_DIR = json.load(open(mf)).get('xml_dir')
    elif args.xml_dir:
        XML_DIR = args.xml_dir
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
