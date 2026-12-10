"""Cache pyin f0 for every verse (wav ∩ xml) -> hakka/estep_exp/cache/f0/<stem>.npz.

f0 grid = basic-pitch grid (22050 Hz, hop 256 -> ~86.13 fps) so it lines up with the posteriorgrams.
Usage: python hakka/estep_exp/cache_f0.py [--workers 14]
"""
import argparse
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C  # noqa: E402


def one(stem):
    out = os.path.join(C.F0_DIR, f'{stem}.npz')
    if os.path.isfile(out):
        return stem, 'cached'
    import librosa
    y, sr = librosa.load(C.wav_path(stem), sr=22050, mono=True)
    f0, vflag, vprob = librosa.pyin(y, fmin=65.0, fmax=1000.0, sr=sr,
                                    frame_length=2048, hop_length=256)
    midi = librosa.hz_to_midi(np.where(np.isnan(f0), 1.0, f0)).astype(np.float32)
    midi[np.isnan(f0)] = np.nan
    np.savez_compressed(out, midi=midi, vprob=vprob.astype(np.float32),
                        vflag=vflag.astype(bool), fps=sr / 256)
    return stem, 'done'


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=14)
    a = ap.parse_args()
    os.makedirs(C.F0_DIR, exist_ok=True)
    stems = C.all_stems()
    print(f'{len(stems)} verses', flush=True)
    with Pool(a.workers) as p:
        for i, (s, st) in enumerate(p.imap_unordered(one, stems), 1):
            print(f'[{i}/{len(stems)}] {st} {s}', flush=True)
