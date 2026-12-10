"""Cache pretrained basic-pitch (ONNX) note/onset posteriorgrams straight from each verse wav
-> hakka/estep_exp/cache/bp/<stem>.npz.   Usage: python hakka/estep_exp/cache_bp.py"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, '/data/hakka/basic-pitch')
import common as C  # noqa: E402

if __name__ == '__main__':
    from basic_pitch.inference import Model, run_inference
    os.makedirs(C.BP_DIR, exist_ok=True)
    model = Model(C.ONNX_MODEL)
    stems = C.all_stems()
    for i, s in enumerate(stems, 1):
        out = os.path.join(C.BP_DIR, f'{s}.npz')
        if os.path.isfile(out):
            continue
        o = run_inference(C.wav_path(s), model)
        np.savez_compressed(out, note=o['note'].astype(np.float32), onset=o['onset'].astype(np.float32))
        print(f'[{i}/{len(stems)}] {s} {o["note"].shape}', flush=True)
