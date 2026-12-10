"""v2 training comparison — does the chosen E-step beat the original EM, epoch by epoch, on the 20-verse test song?

Train: 118 verses of songs 2-6, 9 (song 1 = test; song 6 v17-24 excluded: XML/audio mismatch).
Test : song 1, all 20 verses, manual syllable onsets (pitch from the XML, sung octave). Evaluated after EVERY epoch.
Model: basic-pitch torch port, note+onset heads trained, everything else frozen. Adam 1e-3, batch 16, 60 epochs.

  P    pretrained basic-pitch (no training)                                         -> flat line
  E0   ORIGINAL EM (train_basicpitch.py --iters 4 --epochs 15 --pos-weight 50):
       framedtw labels (frame/86 timing, written octave), re-align with the model's posteriorgram every 15 epochs
  E1   original labels, one-shot (no re-alignment), pos_weight 3                    -> isolates the training recipe
  E2   new E-step: exact frame times + sung octave + f0 cost (α=.25), no mask, pw 3 -> isolates the label fix
  E3   CHOSEN E-step = E2 + reliability mask (drop 30% least reliable notes), pw 3  -> isolates the mask

E-step config is FROZEN from v1 (selected on song 1 v1-5): α=0.25, FlexDTW L=200 ε=17, drop 30%, no snapping.
Pre-declared read-out epochs: 20 (our recipe's length, fixed in v1) and 60 (end of the original EM run).

Usage: python train_compare.py labels                 # A* labels + reliability for the 118 train verses (CPU)
       python train_compare.py train --seed S [--gpu G]
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = '/data/hakka/mynoteem_new'
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, '/data/hakka/basic-pitch')
import common as C  # noqa: E402
import stage_c as SC  # noqa: E402

OUT = os.path.join(C.OUT, 'train_compare')
ALPHA, L, EPS, DROP = 0.25, 200, 17, 0.30          # frozen from v1
EPOCHS, EM_EVERY = 60, 15
LR, BS = 1e-3, 16
RUNS = {'E0': dict(labels='legacy', pw=50.0, mask=False, em=True),
        'E1': dict(labels='legacy', pw=3.0, mask=False, em=False),
        'E2': dict(labels='Astar', pw=3.0, mask=False, em=False),
        'E3': dict(labels='Astar', pw=3.0, mask=True, em=False)}


def cmd_labels(_):
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, 'labels_Astar.json')
    old_p = os.path.join(ROOT, 'runs', '261208_estep_exp', 'stage_c', 'labels_Astar.json')
    lab = json.load(open(old_p)) if os.path.isfile(old_p) else {}   # same α/L/ε, same code
    need = [s for s in C.train_stems() if s not in lab]
    print('reusing', len(lab), 'computing', len(need), flush=True)
    if need:
        lab.update(SC.estep(need, ALPHA, L, EPS))
    lab = {s: lab[s] for s in C.train_stems()}
    json.dump(lab, open(p, 'w'))
    print('labels for', len(lab), 'verses ->', p)


def score_counts(est_by_stem):
    """Per-verse match counts (so any verse subset can be pooled later)."""
    import mir_eval
    out = {}
    for s, est in est_by_stem.items():
        g = C.load_gt(s)
        ri = np.array([[a, b] for a, b, _ in g['ref']])
        rp = mir_eval.util.midi_to_hz(np.array([p for _, _, p in g['ref']]))
        if est:
            ei = np.array([[a, max(b, a + 1e-3)] for a, b, _ in est])
            ep = mir_eval.util.midi_to_hz(np.array([p for _, _, p in est]))
        else:
            ei, ep = np.zeros((0, 2)), np.zeros(0)
        mp = mir_eval.transcription.match_notes(ri, rp, ei, ep, onset_tolerance=0.05, offset_ratio=None)
        mo = mir_eval.transcription.match_note_onsets(ri, ei, onset_tolerance=0.05)
        ex = set(g['anchor_idx'])
        out[s] = dict(tp_p=len(mp), tp=len(mo), nref=len(ri), nest=len(ei),
                      syl_hit=sum(1 for r, _ in mo if r in ex), n_syl=len(ex))
    return out


def pool(counts, stems):
    t = {k: sum(counts[s][k] for s in stems) for k in ('tp_p', 'tp', 'nref', 'nest', 'syl_hit', 'n_syl')}
    f = lambda tp: 2 * tp / max(1, t['nref'] + t['nest'])  # noqa: E731
    return {'COn_F1': f(t['tp']), 'COnP_F1': f(t['tp_p']),
            'COn_P': t['tp'] / max(1, t['nest']), 'COn_R': t['tp'] / max(1, t['nref']),
            'syllable_recall': t['syl_hit'] / max(1, t['n_syl']), 'n_est': t['nest'], 'n_ref': t['nref']}


def evaluate(model, test_hcqt, dev):
    maps = {s: SC.stitch(model, h, dev) for s, h in test_hcqt.items()}
    return score_counts({s: SC.decode(n, o) for s, (n, o, _) in maps.items()})


def cmd_train(args):
    import torch
    import torch.nn.functional as F
    from onsets_and_frames.basic_pitch_torch import BasicPitchTorch
    import train_basicpitch as TB
    dev = f'cuda:{args.gpu}'
    torch.cuda.set_device(dev)
    os.makedirs(OUT, exist_ok=True)
    tr = C.train_stems()
    hc_np, n_win = SC.load_hcqt(tr)
    hcqt = torch.from_numpy(hc_np).to(dev)
    spans, off = [], 0
    for s, w in zip(tr, n_win):
        spans.append((s, off, w)); off += w
    leg_nt = np.concatenate([np.load(os.path.join(C.HCQT_DIR, f'{s}.npz'))['note'] for s in tr]).astype(np.float32)
    leg_ot = np.concatenate([np.load(os.path.join(C.HCQT_DIR, f'{s}.npz'))['onset'] for s in tr]).astype(np.float32)
    lab = json.load(open(os.path.join(OUT, 'labels_Astar.json')))
    test_hcqt = {s: np.load(os.path.join(C.HCQT_DIR, f'{s}.npz'))['hcqt'] for s in C.GT_STEMS}
    out_p = os.path.join(OUT, f'curves_seed{args.seed}.json')
    res = json.load(open(out_p)) if os.path.isfile(out_p) else {}

    def save():
        json.dump(res, open(out_p, 'w'), indent=1, ensure_ascii=False)

    if 'P' not in res:
        res['P'] = evaluate(BasicPitchTorch().to(dev), test_hcqt, dev); save()

    for name, cfg in RUNS.items():
        if name in res and len(res[name]['epochs']) == EPOCHS:
            continue
        t0 = time.time()
        torch.manual_seed(args.seed); np.random.seed(args.seed)
        if cfg['labels'] == 'legacy':
            nt, ot, mk = leg_nt, leg_ot, np.ones(leg_nt.shape[:2], np.float32); tau = None
        else:
            nt, ot, mk, tau = SC.rasterize(lab, tr, n_win, cfg['mask'], DROP)
        nt, ot, mk = (torch.from_numpy(x).to(dev) for x in (nt, ot, mk))
        model = BasicPitchTorch().to(dev); model.freeze_except_note_onset()
        opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=LR)
        g = torch.Generator().manual_seed(args.seed)
        N = hcqt.shape[0]
        rec = {'epochs': [], 'loss': [], 'mask_tau': tau, 'masked_frame_frac': float(1 - mk.mean().item())}
        for ep in range(1, EPOCHS + 1):
            if cfg['em'] and ep > 1 and (ep - 1) % EM_EVERY == 0:    # original EM: re-align every 15 epochs
                nt, ot = TB.estep_targets(model, hcqt, spans, nt, ot, dev)
            model.train(); losses = []
            perm = torch.randperm(N, generator=g)
            for i in range(0, N - BS + 1, BS):
                idx = perm[i:i + BS].to(dev)
                pred = model(hcqt[idx].float())
                m = mk[idx][..., None]
                loss = 0
                for key, tgt in (('note', nt[idx]), ('onset', ot[idx])):
                    p = pred[key].clamp(1e-7, 1 - 1e-7)
                    w = (1.0 + (cfg['pw'] - 1.0) * tgt) * m
                    loss = loss + (F.binary_cross_entropy(p, tgt, reduction='none') * w).sum() / (m.sum() * SC.N_KEYS + 1e-6)
                opt.zero_grad(); loss.backward(); opt.step(); losses.append(loss.item())
            rec['loss'].append(float(np.mean(losses)))
            rec['epochs'].append(evaluate(model, test_hcqt, dev))
            if ep in (20, 60):
                torch.save(model.state_dict(), os.path.join(OUT, f'{name}_seed{args.seed}_ep{ep}.pt'))
            a = pool(rec['epochs'][-1], C.GT_STEMS)
            print(f'{name} seed{args.seed} ep{ep:2d} COn {a["COn_F1"]:.3f} COnP {a["COnP_F1"]:.3f} '
                  f'P {a["COn_P"]:.3f} R {a["COn_R"]:.3f}  {time.time() - t0:.0f}s', flush=True)
        res[name] = rec; save()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['labels', 'train'])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--gpu', type=int, default=0)
    a = ap.parse_args()
    {'labels': cmd_labels, 'train': cmd_train}[a.cmd](a)
