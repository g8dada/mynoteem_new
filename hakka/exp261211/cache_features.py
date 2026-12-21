"""Feature caches for the 261211 series.
  contour : basic-pitch contour output Yp (T,264) per verse      -> hakka/estep_exp/cache/bp_contour/
  crepe   : torchcrepe (full model) f0 + periodicity on the vocal wav   -> hakka/estep_exp/cache/f0x/crepe/
  pesto   : PESTO f0 + confidence                                 -> hakka/estep_exp/cache/f0x/pesto/
Usage: python cache_features.py contour | crepe --gpu G | pesto --gpu G
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import estep2 as E  # noqa: E402

C = E.C


def contour():
    from basic_pitch.inference import Model, run_inference
    os.makedirs(E.CONTOUR_DIR, exist_ok=True)
    model = Model(C.ONNX_MODEL)
    for i, s in enumerate(C.all_stems(), 1):
        out = os.path.join(E.CONTOUR_DIR, f'{s}.npz')
        if os.path.isfile(out):
            continue
        o = run_inference(C.wav_path(s), model)
        np.savez_compressed(out, contour=o['contour'].astype(np.float32))
        print(f'[{i}] {s} {o["contour"].shape}', flush=True)


def crepe(gpu):
    import torch
    import torchcrepe
    import librosa
    d = os.path.join(E.F0X_DIR, 'crepe'); os.makedirs(d, exist_ok=True)
    for i, s in enumerate(C.all_stems(), 1):
        out = os.path.join(d, f'{s}.npz')
        if os.path.isfile(out):
            continue
        y, sr = librosa.load(C.wav_path(s), sr=16000, mono=True)
        x = torch.from_numpy(y)[None]
        f0, per = torchcrepe.predict(x, sr, hop_length=160, fmin=65.0, fmax=1000.0, model='full',
                                     batch_size=1024, device=f'cuda:{gpu}', return_periodicity=True)
        f0, per = f0[0].cpu().numpy(), per[0].cpu().numpy()
        per = torchcrepe.filter.median(torch.from_numpy(per)[None], 3)[0].numpy()
        midi = librosa.hz_to_midi(np.maximum(f0, 1.0)).astype(np.float32)
        np.savez_compressed(out, midi=midi, conf=per.astype(np.float32), times=np.arange(len(midi)) * 0.01)
        print(f'[{i}] crepe {s}', flush=True)


def pesto(gpu):
    import torch
    import torchaudio
    import pesto as P
    d = os.path.join(E.F0X_DIR, 'pesto'); os.makedirs(d, exist_ok=True)
    dev = f'cuda:{gpu}'
    for i, s in enumerate(C.all_stems(), 1):
        out = os.path.join(d, f'{s}.npz')
        if os.path.isfile(out):
            continue
        x, sr = torchaudio.load(C.wav_path(s))
        ts, f0, conf, _ = P.predict(x.mean(0).to(dev), sr, step_size=10., model_name='mir-1k_g7', convert_to_freq=True)
        f0, conf, ts = f0.cpu().numpy().ravel(), conf.cpu().numpy().ravel(), ts.cpu().numpy().ravel() / 1000.0
        midi = (69 + 12 * np.log2(np.maximum(f0, 1.0) / 440)).astype(np.float32)
        np.savez_compressed(out, midi=midi, conf=conf.astype(np.float32), times=ts.astype(np.float32))
        print(f'[{i}] pesto {s}', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('what', choices=['contour', 'crepe', 'pesto'])
    ap.add_argument('--gpu', type=int, default=0)
    a = ap.parse_args()
    {'contour': contour, 'crepe': lambda: crepe(a.gpu), 'pesto': lambda: pesto(a.gpu)}[a.what]()
