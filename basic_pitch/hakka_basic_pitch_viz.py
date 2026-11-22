"""Task 2 — Visualize basic-pitch MIDI against the audio f0 contour.

For each MIDI in hakka_zeroshot_midi/, finds the matching wav, extracts the
audio's fundamental-frequency (f0) contour with librosa.pyin, and draws one PNG
overlaying:
  - the f0 contour of the sung audio  (grey line, in MIDI-pitch units)
  - the transcribed MIDI notes         (orange horizontal bars)

Both are plotted on a shared MIDI-pitch y-axis vs time, so you can see directly
whether the zero-shot transcription follows the sung melody.

INPUTS ARE READ-ONLY. The wavs and MIDI files are only opened for reading.

Usage:
    python hakka_zeroshot_viz.py [--limit N]

Outputs:
    hakka_zeroshot_viz/<SONG>_verse_NN.png
"""

import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import librosa
import numpy as np
import pretty_midi
import soundfile

from viz_common import setup_cjk_font
setup_cjk_font()   # make Chinese song names render instead of tofu boxes

# ---------------------------------------------------------------------------
# Paths / config
# ---------------------------------------------------------------------------
SONG      = '1_33-2HL-212B勸賭歌'
AUDIO_DIR = f'/data/hakka/data_prep/wav_sentence/{SONG}'
HERE      = os.path.dirname(os.path.abspath(__file__))
MIDI_DIR  = os.path.join(HERE, 'basic_pitch_midi')
OUT_DIR   = os.path.join(HERE, 'hakka_basic_pitch_viz')

F0_SR   = 16000                       # sample rate for pyin
FMIN_HZ = librosa.note_to_hz('C2')    # ~65 Hz — low end of the singing range
FMAX_HZ = librosa.note_to_hz('C6')    # ~1047 Hz — high end
PYIN_HOP = 160                        # 10 ms frames at 16 kHz


def load_wav_mono(wav_path, sr):
    """Read a wav read-only -> mono float32 at the requested sample rate."""
    audio, file_sr = soundfile.read(wav_path, dtype='float32')
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if file_sr != sr:
        audio = librosa.resample(audio, orig_sr=file_sr, target_sr=sr)
    return audio.astype(np.float32)


def extract_f0_midi(audio):
    """Return (times, f0_midi) where f0_midi is the pyin contour in MIDI units
    (NaN where unvoiced)."""
    f0_hz, voiced_flag, _ = librosa.pyin(
        audio, sr=F0_SR, fmin=float(FMIN_HZ), fmax=float(FMAX_HZ), hop_length=PYIN_HOP)
    times = librosa.times_like(f0_hz, sr=F0_SR, hop_length=PYIN_HOP)
    f0_midi = librosa.hz_to_midi(f0_hz)
    f0_midi[~voiced_flag] = np.nan   # break the line where unvoiced
    return times, f0_midi


def load_midi_notes(midi_path):
    """Return [[onset_s, offset_s, midi], ...] from a MIDI file."""
    pm = pretty_midi.PrettyMIDI(midi_path)
    notes = []
    for inst in pm.instruments:
        for n in inst.notes:
            notes.append([n.start, n.end, n.pitch])
    notes.sort()
    return notes


def visualize(stem, wav_path, midi_path, out_path):
    audio = load_wav_mono(wav_path, F0_SR)
    dur = len(audio) / F0_SR
    times, f0_midi = extract_f0_midi(audio)
    notes = load_midi_notes(midi_path)

    fig, ax = plt.subplots(figsize=(14, 5))
    fig.suptitle(f'{stem}   —   audio f0 (pyin) vs basic-pitch MIDI   '
                 f'({len(notes)} notes)', fontweight='bold')

    # f0 contour of the audio
    ax.plot(times, f0_midi, color='#555555', linewidth=1.0, label='audio f0 (pyin)', zorder=1)

    # transcribed MIDI notes
    for onset_s, offset_s, midi in notes:
        ax.barh(midi, max(offset_s - onset_s, 0.03), left=onset_s, height=0.6,
                color='#ff7f0e', alpha=0.65, zorder=2)

    # y-range: span both the notes and the voiced f0, with a small margin
    pitches = [m for _, _, m in notes]
    voiced = f0_midi[np.isfinite(f0_midi)]
    lo = int(np.floor(min(list(pitches) + list(voiced)) - 2)) if (pitches or len(voiced)) else 48
    hi = int(np.ceil(max(list(pitches) + list(voiced)) + 2)) if (pitches or len(voiced)) else 72
    ax.set_ylim(lo, hi)
    ax.set_xlim(0, dur)
    ax.set_xlabel('time (s)')
    ax.set_ylabel('MIDI pitch')
    ax.grid(axis='y', alpha=0.25)
    ax.legend(handles=[
        Patch(facecolor='#555555', label='audio f0 (pyin)'),
        Patch(facecolor='#ff7f0e', alpha=0.65, label='basic-pitch MIDI note'),
    ], loc='upper right', fontsize=9)

    plt.tight_layout()
    plt.savefig(out_path, dpi=110, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--limit', type=int, default=None)
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    midis = sorted(f for f in os.listdir(MIDI_DIR) if f.lower().endswith('.mid'))
    if args.limit:
        midis = midis[:args.limit]

    print(f'Rendering {len(midis)} f0-vs-MIDI figures ...')
    for mid in midis:
        stem = os.path.splitext(mid)[0]                 # 1_..._verse_NN
        verse = stem[len(SONG) + 1:]                    # verse_NN
        wav_path = os.path.join(AUDIO_DIR, f'{verse}.wav')
        if not os.path.isfile(wav_path):
            print(f'  SKIP {mid}: no matching wav {wav_path}')
            continue
        out_path = os.path.join(OUT_DIR, f'{stem}.png')
        visualize(stem, wav_path, os.path.join(MIDI_DIR, mid), out_path)
        print(f'  {mid}  ->  {os.path.basename(out_path)}')

    print(f'\nDone. PNGs in: {OUT_DIR}')


if __name__ == '__main__':
    main()
