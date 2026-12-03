"""(B) Precompute basic-pitch frame/onset posteriorgrams for the NoteEM E-step.

Goal (approach B): use basic-pitch (Spotify / Bittner et al. 2022) — which handles
VOCALS well — as the E-step *label generator* for NoteEM, while the trainable backbone
stays OnsetsAndFrames (non-adapter). basic-pitch itself is NOT trained here (it is a
frozen TF/ONNX model); approach A (making it the trainable EM backbone) is future work.

basic-pitch emits per-pitch-per-frame `note` and `onset` maps over the SAME 88 piano
keys (MIDI 21-108) the NoteEM pipeline uses, at ANNOTATIONS_FPS (~86 fps). Because the
frozen model gives identical predictions every epoch, we run it ONCE here and cache the
raw posteriorgrams; `dataset.update_pts` (with BASIC_PITCH_ESTEP set) then loads them,
interpolates to the mel grid, and runs the usual DTW alignment unchanged.

Only the `#0` clips carry an unaligned score label and are aligned in the E-step
(see dataset.load_pts: non-`#0` pitch-shifts get no `unaligned_label`), so we only
transcribe `{group}#0/{group}#0.flac`.

Backend: ONNX (onnxruntime) on CPU, using the bundled nmp.onnx. INPUTS READ-ONLY.

Usage:
    python basic_pitch/precompute_noteem_frames.py \
        [--data-name mirst500_15sec_data_full_zeroshot] \
        [--audio-root /data/hakka/mynoteem_new/data] \
        [--out-dir basic_pitch/noteem_estep_frames] \
        [--limit N]

Output:
    <out-dir>/<group>#0.npz   with arrays note (T,88) and onset (T,88), plus
                              scalar `fps` (ANNOTATIONS_FPS) for provenance.
Point training at it with:
    BASIC_PITCH_ESTEP=<out-dir> python train.py with adapter_mode=False
"""

import argparse
import glob
import os
import sys

import numpy as np

# basic-pitch lives as a sibling repo (not pip-installed); put it on the path.
BASIC_PITCH_REPO = '/data/hakka/basic-pitch'
sys.path.insert(0, BASIC_PITCH_REPO)
from basic_pitch.inference import predict, Model          # noqa: E402
from basic_pitch.constants import ANNOTATIONS_FPS         # noqa: E402

ONNX_MODEL = os.path.join(
    BASIC_PITCH_REPO, 'basic_pitch/saved_models/icassp_2022/nmp.onnx')

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-name', default='mirst500_15sec_data_full_zeroshot',
                    help="Matches train.py's data_name; selects <data-name>_NoteEM_audio.")
    ap.add_argument('--audio-root', default='/data/hakka/mynoteem_new/data',
                    help="Dir holding <data-name>_NoteEM_audio.")
    ap.add_argument('--out-dir', default=os.path.join(HERE, 'noteem_estep_frames'),
                    help="Where the per-clip .npz posteriorgrams are written.")
    ap.add_argument('--audio-dir', default=None,
                    help="Override: glob '<audio-dir>/*#0/*#0.flac' directly (ignores --data-name/--audio-root).")
    ap.add_argument('--limit', type=int, default=None,
                    help="Transcribe only the first N clips (quick smoke test).")
    ap.add_argument('--overwrite', action='store_true',
                    help="Re-transcribe clips whose .npz already exists (default: skip).")
    args = ap.parse_args()

    audio_dir = args.audio_dir or os.path.join(args.audio_root, f'{args.data_name}_NoteEM_audio')
    if not os.path.isdir(audio_dir):
        sys.exit(f'Audio dir not found: {audio_dir}')
    os.makedirs(args.out_dir, exist_ok=True)

    # Only the '#0' clips are aligned in the E-step; transcribe exactly those.
    clips = sorted(glob.glob(os.path.join(audio_dir, '*#0', '*#0.flac')))
    if args.limit:
        clips = clips[:args.limit]
    if not clips:
        sys.exit(f'No "*#0/*#0.flac" clips under {audio_dir}')

    print(f'Loading basic-pitch (ONNX) from {ONNX_MODEL}')
    model = Model(ONNX_MODEL)   # load once, reuse for all clips

    print(f'Transcribing {len(clips)} #0 clips -> {args.out_dir}  (fps={ANNOTATIONS_FPS})')
    n_done = 0
    for flac in clips:
        stem = os.path.basename(flac).rsplit('.', 1)[0]      # '<group>#0'
        out = os.path.join(args.out_dir, f'{stem}.npz')
        if os.path.isfile(out) and not args.overwrite:
            print(f'  skip (cached): {stem}')
            continue
        model_output, _midi, _notes = predict(flac, model)
        # Save the RAW posteriorgrams (pre-threshold). note/onset are (T, 88), column 0
        # = MIDI 21, matching the pipeline's MIN_MIDI=21 / N_KEYS=88 (no pitch remap needed).
        np.savez_compressed(
            out,
            note=model_output['note'].astype(np.float32),
            onset=model_output['onset'].astype(np.float32),
            fps=np.float32(ANNOTATIONS_FPS),
        )
        n_done += 1
        T = model_output['note'].shape[0]
        print(f'  {stem}  ->  {os.path.basename(out)}  [{T} frames]')

    print(f'\nDone. {n_done} transcribed, cache in: {args.out_dir}')


if __name__ == '__main__':
    main()
