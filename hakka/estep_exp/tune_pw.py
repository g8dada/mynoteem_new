"""Recipe tuning WITHOUT the test song: hold out 2 training songs as validation, train on the rest with
A1 labels (no mask), score COnP F1 of the decoded notes vs the validation verses' A1 pseudo-labels.
Picks pos_weight for Stage C."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, '/data/hakka/mynoteem_new')
import common as C  # noqa: E402
import stage_c as S  # noqa: E402
import mir_eval  # noqa: E402
import torch  # noqa: E402
from onsets_and_frames.basic_pitch_torch import BasicPitchTorch  # noqa: E402


def f1_vs_labels(model, stems, hc, lab, dev):
    tp = ne = nr = 0
    for s in stems:
        n, o, _ = S.stitch(model, hc[s], dev)
        est = S.decode(n, o)
        ref = lab[s]['notes']
        ri = np.array([[a, b] for a, b, _ in ref])
        rp = mir_eval.util.midi_to_hz(np.array([p for *_, p in ref]))
        ei = np.array([[a, max(b, a + 1e-3)] for a, b, _ in est]).reshape(-1, 2)
        ep = mir_eval.util.midi_to_hz(np.array([p for *_, p in est]))
        tp += len(mir_eval.transcription.match_notes(ri, rp, ei, ep, onset_tolerance=0.05, offset_ratio=None))
        ne += len(ei); nr += len(ri)
    return {'COnP_F1_vs_pseudolabels': 2 * tp / max(1, ne + nr), 'est_per_ref': ne / max(1, nr)}


def main():
    dev = 'cuda'
    tr = C.train_stems()
    songs = sorted(set(s.rsplit('_verse_', 1)[0] for s in tr))
    val_songs = songs[:2]
    val = [s for s in tr if s.rsplit('_verse_', 1)[0] in val_songs]
    trn = [s for s in tr if s not in val]
    lab = json.load(open(os.path.join(S.OUT, 'labels_A1.json')))
    hc_np, n_win = S.load_hcqt(trn)
    hcqt = torch.from_numpy(hc_np).to(dev)
    hv = {s: np.load(os.path.join(C.HCQT_DIR, f'{s}.npz'))['hcqt'] for s in val}
    nt, ot, mk, _ = S.rasterize(lab, trn, n_win, False, 0.3)
    nt, ot, mk = [torch.from_numpy(x).to(dev) for x in (nt, ot, mk)]
    res = {'val_songs': val_songs, 'n_train': len(trn), 'n_val': len(val)}
    res['pretrained'] = f1_vs_labels(BasicPitchTorch().to(dev), val, hv, lab, dev)
    print('pretrained', res['pretrained'], flush=True)
    for pw in [1, 3, 10, 50]:
        S.PW = pw
        torch.manual_seed(0)
        m = BasicPitchTorch().to(dev)
        m.freeze_except_note_onset()
        S.train(m, hcqt, nt, ot, mk, S.EPOCHS, 0, dev)
        res[f'pw{pw}'] = f1_vs_labels(m, val, hv, lab, dev)
        print('pw', pw, res[f'pw{pw}'], flush=True)
    json.dump(res, open(os.path.join(S.OUT, 'tune_pw.json'), 'w'), indent=2, ensure_ascii=False)


if __name__ == '__main__':
    main()
