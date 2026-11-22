"""Transcribe Hakka singing wavs to MIDI with basic-pitch (Spotify / Bittner et al.
2022, arXiv:2203.09893) — the instrument-agnostic model that DOES handle vocals.

Drop-in replacement for the transcription stage of nakamura/ and muscriptor/: reads
the same 20 verse wavs, writes one MIDI per verse with the same naming
(`<SONG>_verse_NN.mid`, matching the MusicXML stem) so the downstream octave-norm /
alignment / viz / eval scripts run unchanged.

basic-pitch returns frame-level maps AND note-level events in one call; here we
save the note-level MIDI (the alignment input). The frame-level posteriorgram
(model_output['note'/'onset'/'contour']) is what a future frame-level DTW aligner
would use — optionally dumped with --save-frames.

Backend: ONNX (onnxruntime) on CPU, using the bundled nmp.onnx. INPUTS READ-ONLY.

Usage:
    python hakka_basic_pitch.py [--limit N] [--save-frames]
      [--onset-threshold T] [--frame-threshold T] [--max-freq HZ]

Outputs:
    basic_pitch_midi/<SONG>_verse_NN.mid
    basic_pitch_frames/<SONG>_verse_NN.npz   (only with --save-frames)
"""

import argparse
import glob
import os
import sys

import numpy as np

# basic-pitch lives as a sibling repo (not pip-installed); put it on the path.
BASIC_PITCH_REPO = '/data/hakka/basic-pitch'
sys.path.insert(0, BASIC_PITCH_REPO)
from basic_pitch.inference import predict, Model

ONNX_MODEL = os.path.join(
    BASIC_PITCH_REPO, 'basic_pitch/saved_models/icassp_2022/nmp.onnx')

SONG      = '1_33-2HL-212B勸賭歌'
AUDIO_DIR = f'/data/hakka/data_prep/wav_sentence/{SONG}'
HERE      = os.path.dirname(os.path.abspath(__file__))
OUT_MIDI_DIR  = os.path.join(HERE, 'basic_pitch_midi')
OUT_FRAME_DIR = os.path.join(HERE, 'basic_pitch_frames')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--save-frames', action='store_true',
                    help="Also dump the frame-level posteriorgram (note/onset/contour).")
    ap.add_argument('--onset-threshold', type=float, default=0.5)
    ap.add_argument('--frame-threshold', type=float, default=0.3)
    ap.add_argument('--min-note-ms', type=float, default=58.0)
    ap.add_argument('--max-freq', type=float, default=900.0,
                    help="Cap transcribed pitch (Hz) to suppress vocal overtone notes. "
                         "Default 900Hz (~MIDI 81): the sung fundamental tops out ~MIDI 80 "
                         "here, so 900Hz keeps every real note and removes the 1480Hz+ overtone "
                         "cloud (was ~18%% of notes). Pass 0 / a large value to disable.")
    args = ap.parse_args()

    os.makedirs(OUT_MIDI_DIR, exist_ok=True)
    if args.save_frames:
        os.makedirs(OUT_FRAME_DIR, exist_ok=True)

    wavs = sorted(glob.glob(os.path.join(AUDIO_DIR, '*.wav')))
    if args.limit:
        wavs = wavs[:args.limit]

    print(f'Loading basic-pitch (ONNX) from {ONNX_MODEL}')
    model = Model(ONNX_MODEL)   # load once, reuse for all verses

    print(f'Transcribing {len(wavs)} wavs from {AUDIO_DIR}')
    for wav in wavs:
        stem = f'{SONG}_{os.path.splitext(os.path.basename(wav))[0]}'   # 1_..._verse_NN
        model_output, midi_data, note_events = predict(
            wav, model,
            onset_threshold=args.onset_threshold,
            frame_threshold=args.frame_threshold,
            minimum_note_length=args.min_note_ms,
            maximum_frequency=args.max_freq,
        )
        out = os.path.join(OUT_MIDI_DIR, f'{stem}.mid')
        midi_data.write(out)
        if args.save_frames:
            np.savez_compressed(
                os.path.join(OUT_FRAME_DIR, f'{stem}.npz'),
                note=model_output['note'], onset=model_output['onset'],
                contour=model_output['contour'])
        print(f'  {os.path.basename(wav)}  ->  {os.path.basename(out)}  [{len(note_events)} notes]')

    print(f'\nDone. MIDIs in: {OUT_MIDI_DIR}')
    if args.save_frames:
        print(f'Frame-level arrays in: {OUT_FRAME_DIR}')


if __name__ == '__main__':
    main()
