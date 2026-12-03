"""Convert the framedtw-aligned Hakka verses into NoteEM-format audio + labels.

Shared preprocessing for the weakly-supervised fine-tune experiments. For each verse:
  * label  = framedtw aligned score (framedtw/runs/<run>/framedtw_midi/<stem>.mid)
             -> NoteEM TSV (onset,offset,note,velocity,instrument), one dir per verse.
  * audio  = hakka/data/wav_sentence_first_10_songs/<SONG>/verse_NN.wav (44.1k stereo)
             -> 16 kHz mono FLAC at <stem>#0/<stem>#0.flac (NoteEM's #0 clip).

The framedtw MIDI is ALREADY aligned to the audio, so these labels are the fixed
supervised targets — the NoteEM internal DTW E-step is bypassed downstream (re-aligning
already-aligned labels degrades them, measured on MIR-ST500).

`instrument=52` (singing voice) and a single instrument mirror the zeroshot TSVs so the
non-adapter OnsetsAndFrames sees the same label shape it was validated on.

Usage:
    python hakka/prepare_noteem_hakka.py \
        [--run 261127_expert_real_10songs] [--limit N]
Outputs:
    hakka/noteem/audio/<stem>#0/<stem>#0.flac
    hakka/noteem/tsv/<stem>/<stem>.tsv
"""
import argparse
import glob
import os

import numpy as np
import pretty_midi
import soundfile as sf
import librosa

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)   # mynoteem_new
SR = 16000
INSTRUMENT = 52   # singing voice, matches the zeroshot TSVs
VELOCITY = 64


def midi_to_tsv_rows(mid_path):
    """(onset_s, offset_s, note, vel, instrument) rows from an aligned MIDI."""
    pm = pretty_midi.PrettyMIDI(mid_path)
    rows = []
    for inst in pm.instruments:
        for n in inst.notes:
            if n.end <= n.start:
                continue
            vel = int(n.velocity) if 0 < int(n.velocity) < 128 else VELOCITY
            rows.append((n.start, n.end, int(n.pitch), vel, INSTRUMENT))
    rows.sort()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='261127_expert_real_10songs',
                    help='framedtw run holding the aligned MIDIs')
    ap.add_argument('--audio-root', default=os.path.join(HERE, 'data', 'wav_sentence_first_10_songs'))
    ap.add_argument('--out-root', default=os.path.join(HERE, 'noteem'))
    ap.add_argument('--limit', type=int, default=None)
    args = ap.parse_args()

    midi_dir = os.path.join(ROOT, 'framedtw', 'runs', args.run, 'framedtw_midi')
    mids = sorted(glob.glob(os.path.join(midi_dir, '*.mid')))
    if args.limit:
        mids = mids[:args.limit]
    if not mids:
        raise SystemExit(f'No aligned MIDIs under {midi_dir}')

    audio_out = os.path.join(args.out_root, 'audio')
    tsv_out = os.path.join(args.out_root, 'tsv')
    os.makedirs(audio_out, exist_ok=True)
    os.makedirs(tsv_out, exist_ok=True)

    n_ok = n_skip = 0
    total_notes = 0
    for mid in mids:
        stem = os.path.basename(mid)[:-4]              # '<SONG>_verse_NN'
        if '_verse_' not in stem:
            print(f'  skip (no _verse_): {stem}'); n_skip += 1; continue
        song, vtag = stem.rsplit('_verse_', 1)
        wav = os.path.join(args.audio_root, song, f'verse_{vtag}.wav')
        if not os.path.isfile(wav):
            print(f'  skip (no wav): {stem}'); n_skip += 1; continue

        rows = midi_to_tsv_rows(mid)
        if not rows:
            print(f'  skip (no notes): {stem}'); n_skip += 1; continue

        # audio -> 16 kHz mono FLAC at <stem>#0/<stem>#0.flac
        y, sr = sf.read(wav)
        if y.ndim == 2:
            y = y.mean(axis=1)
        if sr != SR:
            y = librosa.resample(y.astype(np.float32), orig_sr=sr, target_sr=SR)
        clip_dir = os.path.join(audio_out, f'{stem}#0')
        os.makedirs(clip_dir, exist_ok=True)
        sf.write(os.path.join(clip_dir, f'{stem}#0.flac'), y.astype(np.float32), SR, format='FLAC')

        # labels -> TSV
        tdir = os.path.join(tsv_out, stem)
        os.makedirs(tdir, exist_ok=True)
        with open(os.path.join(tdir, f'{stem}.tsv'), 'w') as f:
            f.write('# onset,offset,note,velocity,instrument\n')
            for on, off, note, vel, inst in rows:
                f.write(f'{on:.6f}\t{off:.6f}\t{note:.6f}\t{vel:.6f}\t{inst:.6f}\n')
        total_notes += len(rows)
        n_ok += 1

    print(f'\nDone. {n_ok} verses converted ({n_skip} skipped), {total_notes} notes total.')
    print(f'  audio: {audio_out}/<stem>#0/<stem>#0.flac')
    print(f'  tsv:   {tsv_out}/<stem>/<stem>.tsv')


if __name__ == '__main__':
    main()
