"""Pitch-shift augmentation (sox, ±5 semitones, as in the repo's NoteEM preprocessing) + frozen basic-pitch cache.

train/val verses: 11 versions (#-5..#+5); test (and excluded) verses: #+0 only.
  audio_shift/<song>/verse_<tag>#<s>.flac   (22.05 kHz mono)
  bp/<song>/verse_<tag>#<s>.npz              note (T,88), onset (T,88)
Usage: python hakka/exp261221/cache_bp.py [n_workers]
"""
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib as L  # noqa: E402

_M = None


def job(args):
    s, sh = args
    out = L.bp_path(s, sh)
    if os.path.isfile(out):
        return out
    global _M
    if _M is None:
        os.environ.setdefault('OMP_NUM_THREADS', '2')
        from basic_pitch.inference import Model
        _M = Model(L.C.ONNX_MODEL)
    from basic_pitch.inference import run_inference
    song, v = L.parse_stem(s)
    src = L.wav_path(s)
    if sh != 0:
        d = os.path.join(L.DATA, 'audio_shift', song)
        os.makedirs(d, exist_ok=True)
        wav = os.path.join(d, f'verse_{v}#{sh:+d}.flac')
        if not os.path.isfile(wav):
            subprocess.run(['sox', src, '-r', '22050', '-c', '1', wav, 'pitch', str(100 * sh)], check=True,
                           capture_output=True)
        src = wav
    o = run_inference(src, _M)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(out, note=o['note'].astype(np.float32), onset=o['onset'].astype(np.float32))
    return out


if __name__ == '__main__':
    m = L.manifest()
    jobs = []
    for r in m.itertuples():
        s = L.stem(r.song, r.verse)
        for sh in (L.SHIFTS if r.split in ('train', 'val') else [0]):
            jobs.append((s, sh))
    print(len(jobs), 'jobs', flush=True)
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 8) as ex:
        for i, _ in enumerate(ex.map(job, jobs, chunksize=4), 1):
            if i % 200 == 0:
                print(i, flush=True)
    print('done')
