"""Per-verse visualization: basic-pitch transcription + audio f0 on one panel.

For every verse (segment) of the first-10-songs audio, overlays on a single time-vs-MIDI panel:
  * basic-pitch NOTE posteriorgram  (faint grey heatmap, from framedtw frames cache @86fps)
  * basic-pitch TRANSCRIPTION notes (red bars, from the cached bp_notes events)
  * audio f0 contour               (blue line, librosa.pyin on the wav)

Lets you see how the discrete transcription sits on the continuous sung pitch track
(relevant to the 倚字行腔 / pitch-contour analysis).

Usage:
    python hakka/viz_bp_f0.py [--limit N]
Output:
    hakka/viz_bp_f0/<SONG>/<stem>.png   (one per verse)
"""
import argparse
import glob
import json
import os

import numpy as np
import librosa
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
AUDIO_ROOT = os.path.join(HERE, 'data', 'wav_sentence_first_10_songs')
RUN = os.path.join(ROOT, 'framedtw', 'runs', '261127_expert_real_10songs')
BP_NOTES_DIR = os.path.join(RUN, 'bp_notes')
FRAMES_DIR = os.path.join(RUN, 'frames')
OUT_ROOT = os.path.join(HERE, 'viz_bp_f0')
SR = 22050
BP_FPS = 86.13
FMIN, FMAX = librosa.note_to_hz('C2'), librosa.note_to_hz('C6')   # f0 search range for singing


def viz_verse(wav, stem, song, out_png):
    y, _ = librosa.load(wav, sr=SR, mono=True)
    dur = len(y) / SR

    # f0 via pyin -> MIDI (nan where unvoiced => line breaks)
    f0, _, _ = librosa.pyin(y, fmin=FMIN, fmax=FMAX, sr=SR)
    f0_t = librosa.times_like(f0, sr=SR)
    f0_midi = librosa.hz_to_midi(f0)

    # basic-pitch transcription notes [(on,off,midi)]
    nf = os.path.join(BP_NOTES_DIR, f'{stem}.json')
    notes = json.load(open(nf)) if os.path.isfile(nf) else []

    # basic-pitch note posteriorgram (faint background)
    pf = os.path.join(FRAMES_DIR, f'{stem}.npz')
    post = np.load(pf)['note'] if os.path.isfile(pf) else None   # (T,88), col0=MIDI21

    # y-range from what's present
    pitches = [m for _, _, m in notes] + list(f0_midi[~np.isnan(f0_midi)])
    if pitches:
        plo, phi = int(min(pitches)) - 3, int(max(pitches)) + 3
    else:
        plo, phi = 48, 84

    fig, ax = plt.subplots(figsize=(14, 4.2))
    if post is not None:
        T = post.shape[0]
        klo, khi = max(0, plo - 21), min(88, phi - 21 + 1)
        ax.imshow(post[:, klo:khi].T, origin='lower', aspect='auto', cmap='Greys',
                  extent=[0, T / BP_FPS, 21 + klo - 0.5, 21 + khi - 0.5],
                  vmax=np.percentile(post, 99.5), alpha=0.65)
    for on, off, m in notes:
        ax.plot([on, off], [m, m], color='#D62728', lw=4, solid_capstyle='butt', alpha=0.9)
    ax.plot(f0_t, f0_midi, color='#1f77b4', lw=1.4)
    ax.set_xlim(0, dur); ax.set_ylim(plo, phi)
    ax.set_xlabel('time (s)'); ax.set_ylabel('MIDI pitch')
    ax.set_title(f'{stem}  —  basic-pitch transcription (red) + f0 (blue) on note posteriorgram', fontsize=10)
    ax.legend(handles=[Line2D([0], [0], color='#D62728', lw=4, label='basic-pitch transcription'),
                       Line2D([0], [0], color='#1f77b4', lw=1.6, label='f0 (pyin)'),
                       Line2D([0], [0], color='#999', lw=6, alpha=0.5, label='note posteriorgram')],
              loc='upper right', fontsize=8, framealpha=0.9)
    ax.grid(alpha=0.2)
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    plt.tight_layout(); plt.savefig(out_png, dpi=120, bbox_inches='tight'); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=None, help='only first N verses (smoke test)')
    args = ap.parse_args()
    wavs = sorted(glob.glob(os.path.join(AUDIO_ROOT, '*', '*.wav')))
    if args.limit:
        wavs = wavs[:args.limit]
    print(f'Rendering {len(wavs)} verses -> {OUT_ROOT}')
    for i, wav in enumerate(wavs, 1):
        song = os.path.basename(os.path.dirname(wav))
        vtag = os.path.splitext(os.path.basename(wav))[0]          # verse_NN
        stem = f'{song}_{vtag}'
        out = os.path.join(OUT_ROOT, song, f'{stem}.png')
        try:
            viz_verse(wav, stem, song, out)
        except Exception as e:
            print(f'  [{i}] FAIL {stem}: {e}'); continue
        if i % 20 == 0 or i == len(wavs):
            print(f'  {i}/{len(wavs)}')
    print(f'Done. Panels under {OUT_ROOT}/<song>/')


if __name__ == '__main__':
    main()
