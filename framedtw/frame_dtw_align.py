"""Frame-level DTW alignment (option A, standalone prototype).

Implements the professor's idea: instead of decoding the audio into notes and
aligning note-sequences (brittle), align the SCORE directly against basic-pitch's
frame-level pitch posteriorgram.

Pipeline per verse:
  audio posteriorgram  basic_pitch/basic_pitch_frames/<stem>.npz  ['note'] (T,88) @86fps
  score                basic_pitch/hakka_alignment/<stem>_fmt3x.txt  (tick,dur,pitch)
  -> fold both to 12-bin CHROMA (octave-invariant: kills the octave offset for free)
  -> cost = 1 - cosine(audio_chroma, score_chroma)   (T_audio x T_score)
  -> librosa.sequence.dtw -> monotonic warp path
  -> map each score note's onset/offset (score-time) to audio-seconds
  => aligned score (pseudo-label), written as MIDI, plus a diagnostic figure.

No note decoding on the audio side, so melismas are a smear the path glides over
and octave errors are removed by the chroma folding.

Usage:
    python frame_dtw_align.py [--limit N]

Outputs:
    framedtw_midi/<stem>.mid   (score retimed to the audio by frame-level DTW)
    framedtw_viz/<stem>.png    (posteriorgram + aligned score, and the DTW path)
"""

import argparse
import glob
import os
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import librosa
import pretty_midi

import sys
sys.path.insert(0, '/data/hakka/mynoteem_new/basic_pitch')
from viz_common import setup_cjk_font
setup_cjk_font()

BP_DIR     = '/data/hakka/mynoteem_new/basic_pitch'
FRAMES_DIR = os.path.join(BP_DIR, 'basic_pitch_frames')
SCORE_DIR  = os.path.join(BP_DIR, 'hakka_alignment')     # *_fmt3x.txt (tick, dur, pitch)
HERE       = os.path.dirname(os.path.abspath(__file__))
OUT_MIDI   = os.path.join(HERE, 'framedtw_midi')
OUT_VIZ    = os.path.join(HERE, 'framedtw_viz')

FPS      = 86          # basic-pitch ANNOTATIONS_FPS
NOTE_B0  = 21          # note-map bin 0 = MIDI 21 (A0)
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
    """[(onset_tick, dur_ticks, midi_pitch), ...] score notes, in order."""
    notes = []
    for ln in open(path):
        if ln.startswith('//'):
            continue
        c = ln.rstrip('\n').split('\t')
        if len(c) < 8 or not c[0].lstrip('-').isdigit() or c[6] != 'chord':
            continue
        tick, dur = int(c[0]), int(c[7])
        pit = next((sitch_to_midi(t) for t in c if _NOTE_RE.match(t)), None)
        if pit is not None:
            notes.append((tick, dur, pit))
    return notes


def parse_lyrics_ordered(xml_path):
    """Lyrics in score order (one per distinct note, None if none) — ties stripped,
    grace notes skipped, so it lines up 1:1 by index with parse_fmt3x. Same method
    as hakka_alignment_viz.py (keying by (tick,pitch) is unreliable past measure ~15)."""
    if not os.path.isfile(xml_path):
        return []
    try:
        import music21
        s = music21.converter.parse(xml_path).stripTies()
        return [(n.lyric or None) for n in s.flatten().notes if not n.duration.isGrace]
    except Exception:
        return []


def to_chroma(pitch_map, base_midi):
    """(T, n_bins) semitone map -> (T, 12) L2-normalized chroma (octave-folded)."""
    T, n = pitch_map.shape
    ch = np.zeros((T, 12), dtype=np.float32)
    for i in range(n):
        ch[:, (base_midi + i) % 12] = np.maximum(ch[:, (base_midi + i) % 12], pitch_map[:, i])
    ch /= (np.linalg.norm(ch, axis=1, keepdims=True) + 1e-9)
    return ch


def render_score_chroma(notes, T):
    """Score -> (T, 12) chroma template, tick laid out linearly over T frames.
    Returns (chroma, tick_max) so note frames can be computed consistently."""
    tick_max = max(t + d for t, d, _ in notes)
    S = np.zeros((T, 12), dtype=np.float32)
    for tick, dur, pit in notes:
        f0 = int(tick / tick_max * (T - 1))
        f1 = int((tick + dur) / tick_max * (T - 1))
        S[f0:max(f1, f0) + 1, pit % 12] = 1.0
    S /= (np.linalg.norm(S, axis=1, keepdims=True) + 1e-9)
    return S, tick_max


def align(stem):
    npz   = np.load(os.path.join(FRAMES_DIR, f'{stem}.npz'))
    note  = npz['note']                              # (T, 88)
    notes = parse_fmt3x(os.path.join(SCORE_DIR, f'{stem}_fmt3x.txt'))
    T = note.shape[0]

    A = to_chroma(note, NOTE_B0)                     # audio chroma (T,12)
    S, tick_max = render_score_chroma(notes, T)      # score chroma (T,12)

    C = 1.0 - A @ S.T                                # cost (T_audio, T_score)
    _, wp = librosa.sequence.dtw(C=C)                # wp: (K,2) [audio_frame, score_frame], reversed
    wp = wp[::-1]

    # score_frame -> mean audio_frame
    s2a = {}
    for ai, sj in wp:
        s2a.setdefault(int(sj), []).append(int(ai))
    sf_sorted = np.array(sorted(s2a))
    af_mean   = np.array([np.mean(s2a[k]) for k in sf_sorted])

    def score_tick_to_sec(tk):
        sf = tk / tick_max * (T - 1)
        af = np.interp(sf, sf_sorted, af_mean)
        return af / FPS

    aligned = []
    for tick, dur, pit in notes:
        on = score_tick_to_sec(tick)
        off = max(score_tick_to_sec(tick + dur), on + 1e-3)
        aligned.append((on, off, pit))
    return aligned, note, wp, T


def write_midi(aligned, path):
    pm = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(program=0, name='framedtw_aligned_score')
    for on, off, pit in aligned:
        inst.notes.append(pretty_midi.Note(velocity=100, pitch=int(pit), start=float(on), end=float(off)))
    pm.instruments.append(inst)
    pm.write(path)


def visualize(stem, aligned, note, wp, T, lyrics, out_path):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 9),
                                   gridspec_kw=dict(height_ratios=[2, 1], hspace=0.25))
    fig.suptitle(f'{stem} — frame-level DTW alignment (score chroma → basic-pitch posteriorgram)',
                 fontweight='bold', fontsize=12)

    # Panel 1: posteriorgram + aligned score (score shifted -12 into the sung octave to overlay)
    extent = [0, T / FPS, NOTE_B0, NOTE_B0 + note.shape[1]]
    ax1.imshow(note.T, origin='lower', aspect='auto', extent=extent,
               cmap='magma', vmin=0, vmax=max(0.3, note.max()))
    for i, (on, off, pit) in enumerate(aligned):
        w = max(off - on, 0.05)
        ax1.add_patch(plt.Rectangle((on, pit - 12 - 0.5), w, 1.0,
                                    fill=False, edgecolor='#39d0ff', linewidth=1.3))
        lyr = lyrics[i] if i < len(lyrics) else None
        if lyr:
            ax1.text(on + w / 2, pit - 12 + 0.6, lyr, fontsize=7, ha='center',
                     va='bottom', color='white', clip_on=True)
    allp = [p - 12 for _, _, p in aligned]
    if allp:
        ax1.set_ylim(min(allp) - 3, max(allp) + 3)
    ax1.set_xlim(0, T / FPS)
    ax1.set_ylabel('MIDI pitch')
    ax1.set_title('basic-pitch posteriorgram (heat) + DTW-aligned score notes (cyan, shifted to sung octave)',
                  fontsize=9, loc='left')

    # Panel 2: DTW warp path (audio time vs score position)
    ax2.plot(wp[:, 0] / FPS, wp[:, 1] / (T - 1), color='#2ca02c', linewidth=1.5)
    ax2.plot([0, T / FPS], [0, 1], color='grey', linestyle='--', linewidth=0.8,
             label='constant-tempo diagonal')
    ax2.set_xlim(0, T / FPS); ax2.set_ylim(0, 1)
    ax2.set_xlabel('audio time (s)'); ax2.set_ylabel('score position (fraction)')
    ax2.set_title('DTW warp path — smooth & monotonic = stable alignment; jumps = trouble',
                  fontsize=9, loc='left')
    ax2.legend(fontsize=8, loc='lower right'); ax2.grid(alpha=0.25)

    plt.savefig(out_path, dpi=110, bbox_inches='tight')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=None)
    args = ap.parse_args()
    os.makedirs(OUT_MIDI, exist_ok=True)
    os.makedirs(OUT_VIZ, exist_ok=True)

    stems = sorted(os.path.basename(f)[:-4] for f in glob.glob(os.path.join(FRAMES_DIR, '*.npz')))
    if args.limit:
        stems = stems[:args.limit]

    print(f'Frame-level DTW aligning {len(stems)} verses')
    for stem in stems:
        aligned, note, wp, T = align(stem)
        lyrics = parse_lyrics_ordered(os.path.join(SCORE_DIR, f'{stem}.xml'))
        write_midi(aligned, os.path.join(OUT_MIDI, f'{stem}.mid'))
        visualize(stem, aligned, note, wp, T, lyrics, os.path.join(OUT_VIZ, f'{stem}.png'))
        print(f'  {stem}  [{len(aligned)} score notes placed]')
    print(f'\nDone. MIDI in {OUT_MIDI}\n      viz  in {OUT_VIZ}')


if __name__ == '__main__':
    main()
