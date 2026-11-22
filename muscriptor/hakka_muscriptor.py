"""Transcribe Hakka singing wavs to MIDI with MuScriptor (Kyutai/Mirelo AMT).

Drop-in replacement for nakamura/hakka_zeroshot.py's transcription stage: it
reads the same 20 verse wavs and writes one MIDI per verse with the same naming
(`<SONG>_verse_NN.mid`, matching the MusicXML stem) so the downstream alignment /
viz / eval scripts work unchanged.

Uses MuScriptor's Python API (no CLI/`typer` needed):
    TranscriptionModel.load_model(size) -> .transcribe_and_postprocess(wav)
`transcribe_and_postprocess` returns lag-corrected MIDI bytes; export defaults to
quantize=False, so note timing stays continuous (what alignment wants).

REQUIRES HuggingFace auth (weights are gated, CC BY-NC 4.0):
    1. Accept the license at https://huggingface.co/MuScriptor/muscriptor-<size>
    2. `huggingface-cli login`  (or export HF_TOKEN=hf_...)

INPUTS ARE READ-ONLY.

Usage:
    python hakka_muscriptor.py [--limit N] [--model small|medium|large]

Outputs:
    muscriptor_midi/<SONG>_verse_NN.mid
"""

import argparse
import glob
import os
import sys

# MuScriptor lives as a sibling repo (not pip-installed); put it on the path.
MUSCRIPTOR_REPO = '/data/hakka/muscriptor'
sys.path.insert(0, MUSCRIPTOR_REPO)
from muscriptor import TranscriptionModel
from muscriptor.utils.midi import ExportOptions

SONG      = '1_33-2HL-212B勸賭歌'
AUDIO_DIR = f'/data/hakka/data_prep/wav_sentence/{SONG}'
OUT_MIDI_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'muscriptor_midi')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--limit', type=int, default=None,
                        help='Transcribe only the first N wavs (quick test).')
    parser.add_argument('--model', default=os.environ.get('MUSCRIPTOR_MODEL', 'small'),
                        choices=['small', 'medium', 'large'],
                        help='MuScriptor variant (default: small; medium/large = more accurate).')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()

    os.makedirs(OUT_MIDI_DIR, exist_ok=True)
    wavs = sorted(glob.glob(os.path.join(AUDIO_DIR, '*.wav')))
    if args.limit:
        wavs = wavs[:args.limit]

    print(f'Loading MuScriptor "{args.model}" on {args.device} '
          f'(downloads from HuggingFace on first use — needs auth) ...')
    model = TranscriptionModel.load_model(args.model, device=args.device)

    print(f'Transcribing {len(wavs)} wavs from {AUDIO_DIR}')
    # Use transcribe() + events_to_midi_bytes() rather than transcribe_and_postprocess():
    # the latter runs beat detection (needs the extra `beat_this` package) and is only
    # for grid-quantized/sheet output. For alignment we want the raw, un-quantized note
    # timing, and the ~25ms global lag it leaves is harmless (the score-follower estimates
    # its own tempo). So skip the beat grid entirely.
    export = ExportOptions()   # quantize=False
    for wav in wavs:
        stem = f'{SONG}_{os.path.splitext(os.path.basename(wav))[0]}'   # 1_..._verse_NN
        midi_bytes = model.events_to_midi_bytes(
            model.transcribe(wav), beat_grid=None, export=export)
        out = os.path.join(OUT_MIDI_DIR, f'{stem}.mid')
        with open(out, 'wb') as f:
            f.write(midi_bytes)
        print(f'  {os.path.basename(wav)}  ->  {os.path.basename(out)}')

    print(f'\nDone. MIDIs in: {OUT_MIDI_DIR}')


if __name__ == '__main__':
    main()
