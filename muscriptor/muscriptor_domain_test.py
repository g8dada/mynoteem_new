"""Evidence: MuScriptor transcribes PIANO but emits NOTHING for Hakka singing.

Proves the "domain gap" claim is real (not a broken setup): run the SAME MuScriptor
model on two 20-second clips that both clearly contain audio —
  (1) MAESTRO solo piano  -> many notes   (model works)
  (2) Hakka a cappella singing -> 0 notes (model silent)
and show, per clip, a log-mel spectrogram (signal IS present) above MuScriptor's
transcription (piano roll). The empty singing panel next to the clear singing
spectrogram is the evidence.

INPUTS READ-ONLY (clips are trimmed in-memory, source wavs untouched).

Usage:  python muscriptor_domain_test.py
Output: muscriptor_domain_gap.png
"""

import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import librosa
import soundfile as sf
import torch

from viz_common import setup_cjk_font
setup_cjk_font()   # render 勸賭歌 instead of tofu boxes

sys.path.insert(0, '/data/hakka/muscriptor')
from muscriptor import TranscriptionModel, NoteStartEvent, NoteEndEvent

HERE = os.path.dirname(os.path.abspath(__file__))
OUT  = os.path.join(HERE, 'muscriptor_domain_gap.png')
SECONDS = 20.0

CLIPS = [
    ('MAESTRO solo piano',
     '/data/hakka/MIDI2ScoreTransformer/midi2scoretransformer/data/maestro/'
     'MIDI-Unprocessed_01_R1_2006_01-09_ORIG_MID--AUDIO_01_R1_2006_01_Track01_wav.wav'),
    ('Hakka a cappella singing (勸賭歌 verse_01)',
     '/data/hakka/data_prep/wav_sentence/1_33-2HL-212B勸賭歌/verse_01.wav'),
]


def load_trim(path, seconds):
    audio, sr = sf.read(path, dtype='float32')
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return audio[:int(seconds * sr)], sr


def transcribe_notes(model, audio, sr):
    """Run MuScriptor on an in-memory clip -> [(start, end, pitch, instrument), ...]."""
    events = list(model.transcribe((torch.from_numpy(audio), sr)))
    opened, notes = {}, []
    for ev in events:
        if isinstance(ev, NoteStartEvent):
            opened[ev.index] = (ev.start_time, ev.pitch, ev.instrument)
        elif isinstance(ev, NoteEndEvent) and ev.start_event_index in opened:
            st, p, inst = opened.pop(ev.start_event_index)
            notes.append((st, ev.end_time, p, inst))
    return notes


def main():
    print('Loading MuScriptor small ...')
    model = TranscriptionModel.load_model('small', device='cuda')

    fig, axes = plt.subplots(2, 2, figsize=(16, 9),
                             gridspec_kw=dict(height_ratios=[1, 1.2], hspace=0.28, wspace=0.15))
    fig.suptitle('MuScriptor domain gap — same model, two clips with clear audio:\n'
                 'transcribes piano richly, emits NOTHING for a cappella singing',
                 fontweight='bold', fontsize=13)

    for col, (label, path) in enumerate(CLIPS):
        audio, sr = load_trim(path, SECONDS)
        notes = transcribe_notes(model, audio, sr)
        print(f'{label}: {len(notes)} notes')

        # top: log-mel spectrogram (evidence the signal is there)
        y16 = librosa.resample(audio, orig_sr=sr, target_sr=16000)
        S = librosa.power_to_db(librosa.feature.melspectrogram(
            y=y16, sr=16000, n_mels=128, fmax=8000), ref=np.max)
        ax_s = axes[0, col]
        ax_s.imshow(S, origin='lower', aspect='auto', cmap='magma',
                    extent=[0, SECONDS, 0, 8000])
        ax_s.set_title(f'{label}\naudio (log-mel spectrogram) — signal clearly present',
                       fontsize=10)
        ax_s.set_ylabel('freq (Hz)'); ax_s.set_xlim(0, SECONDS)

        # bottom: MuScriptor transcription (piano roll), fixed full MIDI range
        ax_t = axes[1, col]
        for st, en, pit, inst in notes:
            colr = '#d62728' if inst == 'drums' else '#1f77b4'
            ax_t.barh(pit, max(en - st, 0.05), left=st, height=0.9, color=colr, alpha=0.7)
        ax_t.set_xlim(0, SECONDS); ax_t.set_ylim(21, 108)
        ax_t.set_xlabel('time (s)'); ax_t.set_ylabel('MIDI pitch')
        ax_t.set_title(f'MuScriptor output: {len(notes)} notes', fontsize=11, fontweight='bold',
                       color=('#2ca02c' if notes else '#d62728'))
        ax_t.grid(axis='y', alpha=0.2)
        if not notes:
            ax_t.text(SECONDS / 2, 64, '0 NOTES\nnothing emitted', ha='center', va='center',
                      fontsize=22, fontweight='bold', color='#d62728',
                      bbox=dict(boxstyle='round', facecolor='#ffecec', edgecolor='#d62728'))

    plt.savefig(OUT, dpi=120, bbox_inches='tight')
    plt.close(fig)
    print(f'\nSaved: {OUT}')


if __name__ == '__main__':
    main()
