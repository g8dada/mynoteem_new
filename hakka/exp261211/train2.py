"""Training harness for the 261211 series (one config x one seed per call; resumable).

Train = 106 verses (lib.TRAIN), pseudo-label validation = 12 held-out training verses (lib.VAL),
test = song 1 (20 verses, certified GT). basic-pitch torch port, Adam, batch 16, 60 epochs, pw 3.

Logged EVERY epoch (-> runs/261211_exp/train/<cfg>/seed<S>/log.json):
  train loss total / note head / onset head  (masked, exactly the optimised quantity)
  val   loss total / note / onset            (same labels+masks, on the 12 held-out training verses)
  GT onset loss                              (onset-head BCE vs the manual GT onsets of song 1; DIAGNOSTIC ONLY)
  test counts (fixed thresholds)             -> COn/COnP P/R/F1 at any verse subset
Read-outs: ES = epoch of minimum val loss (headline), ep20, ep60. At each read-out also the decode
thresholds tuned on dev v1-5, and the decoded notes (for piano rolls).

Config keys (CONFIGS below): labels (json in runs/261211_exp/labels/), layers (S4|S2|S2on|S6),
lr, pw, mask (use the label file's per-note 'keep'), pitch_mask (use 'pitch_ok': note-head loss only on
notes whose sung pitch agrees with the f0 extractors; onset head trains on all kept notes).
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lib as L  # noqa: E402

C = L.C
EPOCHS, BS = 60, 16
LAYERS = {'S4': ('note1', 'note2', 'onset1', 'onset2'),
          'S2': ('note2', 'onset2'),
          'S2on': ('onset1', 'onset2'),
          'S6': ('contour1', 'contour2', 'note1', 'note2', 'onset1', 'onset2')}
BASE = dict(labels='N0', layers='S4', lr=1e-3, pw=3.0, mask=True, pitch_mask=False, pitch_src='score')
CONFIGS = {
    # Exp 0
    'B0': dict(),                                        # = old E3 recipe on the new split
    # Exp 3: which layers
    'S2': dict(layers='S2'),
    'S2_lr3e-3': dict(layers='S2', lr=3e-3),
    'S2on': dict(layers='S2on'),
    'S6': dict(layers='S6'),
}
LABEL_DIR = os.path.join(L.EXP, 'labels')
TRAIN_DIR = os.path.join(L.EXP, 'train')


def cfg_of(name):
    extra = json.load(open(os.path.join(TRAIN_DIR, 'extra_configs.json'))) \
        if os.path.isfile(os.path.join(TRAIN_DIR, 'extra_configs.json')) else {}
    d = dict(BASE); d.update(CONFIGS.get(name, extra.get(name, {})))
    if name not in CONFIGS and name not in extra:
        raise KeyError(name)
    return d


def load_labels(name):
    return json.load(open(os.path.join(LABEL_DIR, f'{name}.json')))


def rasterize(lab, stems, use_mask, use_pitch_mask):
    """-> hcqt (N,8,172,264) f16, note/onset targets (N,172,88), frame masks for note & onset heads (N,172)."""
    H, NT, OT, MN, MO = [], [], [], [], []
    for s in stems:
        h = np.load(os.path.join(C.HCQT_DIR, f'{s}.npz'))['hcqt']
        H.append(h)
        notes = lab[s]['notes']
        keep = lab[s].get('keep', [True] * len(notes)) if use_mask else [True] * len(notes)
        pok = lab[s].get('pitch_ok', [True] * len(notes)) if use_pitch_mask else [True] * len(notes)
        for i in range(len(h)):
            w0 = float(i)
            nt = np.zeros((L.N_FRAMES, L.N_KEYS), np.float32); ot = np.zeros_like(nt)
            mn = np.ones(L.N_FRAMES, np.float32); mo = np.ones(L.N_FRAMES, np.float32)
            for (on, off, p), k_ok, p_ok in zip(notes, keep, pok):
                a, b = (on - w0) * L.FPS, (off - w0) * L.FPS
                if b < 0 or a >= L.N_FRAMES:
                    continue
                ia, ib = max(0, int(round(a))), min(L.N_FRAMES, int(round(b)))
                if not k_ok:
                    lo = max(0, int(round(a - 0.05 * L.FPS)))
                    mn[lo:ib] = 0.0; mo[lo:ib] = 0.0
                    continue
                if not p_ok:
                    mn[ia:ib] = 0.0
                k = int(p) - C.MIDI_LOW
                if 0 <= k < L.N_KEYS:
                    nt[ia:ib, k] = 1.0
                    if 0 <= int(round(a)) < L.N_FRAMES:
                        ot[int(round(a)), k] = 1.0
            NT.append(nt); OT.append(ot); MN.append(mn); MO.append(mo)
    return (np.concatenate(H).astype(np.float16), np.stack(NT), np.stack(OT), np.stack(MN), np.stack(MO))


def gt_onset_targets(test_hcqt):
    """Onset targets from the manual GT of song 1 (all ref notes, ±1 frame) for the diagnostic GT loss."""
    H, OT = [], []
    for s, h in test_hcqt.items():
        ref = C.load_gt(s)['ref']
        for i in range(len(h)):
            ot = np.zeros((L.N_FRAMES, L.N_KEYS), np.float32)
            for on, _, p in ref:
                f = int(round((on - i) * L.FPS)); k = int(p) - C.MIDI_LOW
                if 0 <= k < L.N_KEYS:
                    for df in (-1, 0, 1):
                        if 0 <= f + df < L.N_FRAMES:
                            ot[f + df, k] = 1.0
            OT.append(ot)
        H.append(h)
    return np.concatenate(H).astype(np.float16), np.stack(OT)


def head_loss(pred, tgt, m, pw):
    import torch.nn.functional as F
    p = pred.clamp(1e-7, 1 - 1e-7)
    w = (1.0 + (pw - 1.0) * tgt) * m[..., None]
    return (F.binary_cross_entropy(p, tgt, reduction='none') * w).sum() / (m.sum() * L.N_KEYS + 1e-6)


def batch_losses(model, data, idx, pw, dev):
    import torch
    hc, nt, ot, mn, mo = data
    x = torch.as_tensor(hc[idx]).to(dev).float()
    pred = model(x)
    ln = head_loss(pred['note'], torch.as_tensor(nt[idx]).to(dev), torch.as_tensor(mn[idx]).to(dev), pw)
    lo = head_loss(pred['onset'], torch.as_tensor(ot[idx]).to(dev), torch.as_tensor(mo[idx]).to(dev), pw)
    return ln, lo


def eval_loss(model, data, pw, dev, bs=64):
    import torch
    model.eval()
    N = len(data[0]); tn = to = 0.0; nb = 0
    with torch.no_grad():
        for i in range(0, N, bs):
            idx = np.arange(i, min(N, i + bs))
            ln, lo = batch_losses(model, data, idx, pw, dev)
            tn += ln.item() * len(idx); to += lo.item() * len(idx); nb += len(idx)
    return tn / nb, to / nb


def gt_loss(model, gt, pw, dev, bs=64):
    import torch
    model.eval()
    hc, ot = gt
    tot = 0.0
    with torch.no_grad():
        for i in range(0, len(hc), bs):
            x = torch.as_tensor(hc[i:i + bs]).to(dev).float()
            pred = model(x)['onset']
            m = torch.ones(pred.shape[:2], device=dev)
            tot += head_loss(pred, torch.as_tensor(ot[i:i + bs]).to(dev), m, pw).item() * len(x)
    return tot / len(hc)


def readout(model, test_hcqt, dev):
    maps = {s: L.stitch(model, h, dev) for s, h in test_hcqt.items()}
    fixed, tuned = L.eval_maps(maps, tuned=True)
    notes = {s: L.decode(n, o) for s, (n, o, _) in maps.items()}
    return {'counts': fixed, 'tuned_thr': tuned['thr'], 'tuned_counts': tuned['counts'], 'notes': notes}


def run(name, seed, gpu):
    import torch
    from onsets_and_frames.basic_pitch_torch import BasicPitchTorch
    cfg = cfg_of(name)
    out = os.path.join(TRAIN_DIR, name, f'seed{seed}')
    os.makedirs(out, exist_ok=True)
    if os.path.isfile(os.path.join(out, 'log.json')) and json.load(open(os.path.join(out, 'log.json'))).get('done'):
        print(name, seed, 'already done'); return
    dev = f'cuda:{gpu}'
    torch.cuda.set_device(dev)
    lab = load_labels(cfg['labels'])
    t0 = time.time()
    tr = rasterize(lab, L.TRAIN, cfg['mask'], cfg['pitch_mask'])
    va = rasterize(lab, L.VAL, cfg['mask'], cfg['pitch_mask'])
    test_hcqt = L.load_test_hcqt()
    gt = gt_onset_targets(test_hcqt)
    print(f'{name} seed{seed}: data {time.time() - t0:.0f}s  train windows {len(tr[0])}  val {len(va[0])}', flush=True)

    torch.manual_seed(seed); np.random.seed(seed)
    model = BasicPitchTorch().to(dev)
    for k, c in model.convs.items():
        for p in c.parameters():
            p.requires_grad = k in LAYERS[cfg['layers']]
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=cfg['lr'])
    g = torch.Generator().manual_seed(seed)
    N = len(tr[0])
    log = {'cfg': cfg, 'name': name, 'seed': seed, 'n_params': int(sum(p.numel() for p in params)),
           'masked_frame_frac_note': float(1 - tr[3].mean()), 'masked_frame_frac_onset': float(1 - tr[4].mean()),
           'epoch': [], 'train_loss': [], 'train_note': [], 'train_onset': [], 'val_loss': [], 'val_note': [],
           'val_onset': [], 'gt_onset_loss': [], 'grad_norm': [], 'test_counts': []}
    # epoch 0 = pretrained, so every curve starts from the same point
    vn, vo = eval_loss(model, va, cfg['pw'], dev)
    log['epoch0'] = {'val_loss': vn + vo, 'val_note': vn, 'val_onset': vo, 'gt_onset_loss': gt_loss(model, gt, cfg['pw'], dev),
                     'test_counts': L.eval_maps({s: L.stitch(model, h, dev) for s, h in test_hcqt.items()})[0]}
    best = (np.inf, 0)
    reads = {}
    for ep in range(1, EPOCHS + 1):
        model.train()
        perm = torch.randperm(N, generator=g).numpy()
        ln_s = lo_s = gn_s = 0.0; nb = 0
        for i in range(0, N - BS + 1, BS):
            idx = np.sort(perm[i:i + BS])
            model.train()
            ln, lo = batch_losses(model, tr, idx, cfg['pw'], dev)
            loss = ln + lo
            opt.zero_grad(); loss.backward()
            gn_s += float(torch.sqrt(sum((p.grad ** 2).sum() for p in params if p.grad is not None)))
            opt.step()
            ln_s += ln.item(); lo_s += lo.item(); nb += 1
        vn, vo = eval_loss(model, va, cfg['pw'], dev)
        maps = {s: L.stitch(model, h, dev) for s, h in test_hcqt.items()}
        log['epoch'].append(ep)
        log['train_note'].append(ln_s / nb); log['train_onset'].append(lo_s / nb); log['train_loss'].append((ln_s + lo_s) / nb)
        log['val_note'].append(vn); log['val_onset'].append(vo); log['val_loss'].append(vn + vo)
        log['gt_onset_loss'].append(gt_loss(model, gt, cfg['pw'], dev))
        log['grad_norm'].append(gn_s / nb)
        log['test_counts'].append(L.eval_maps(maps)[0])
        if vn + vo < best[0]:
            best = (vn + vo, ep)
            torch.save(model.state_dict(), os.path.join(out, 'best_val.pt'))
        if ep % 5 == 0:
            torch.save(model.state_dict(), os.path.join(out, f'ep{ep:02d}.pt'))
        if ep in (20, 60):
            reads[f'ep{ep}'] = readout(model, test_hcqt, dev); reads[f'ep{ep}']['epoch'] = ep
        a = L.pool(log['test_counts'][-1], L.GT)
        print(f'{name} s{seed} ep{ep:2d} train {log["train_loss"][-1]:.4f} val {vn + vo:.4f} gt {log["gt_onset_loss"][-1]:.4f} '
              f'COn {a["COn_F1"]:.3f} (P {a["COn_P"]:.3f} R {a["COn_R"]:.3f}) COnP {a["COnP_F1"]:.3f}  {time.time() - t0:.0f}s',
              flush=True)
    model.load_state_dict(torch.load(os.path.join(out, 'best_val.pt'), map_location=dev))
    reads['ES'] = readout(model, test_hcqt, dev); reads['ES']['epoch'] = best[1]
    log['es_epoch'] = best[1]
    log['readouts'] = {k: {kk: vv for kk, vv in v.items() if kk != 'notes'} for k, v in reads.items()}
    json.dump({k: v['notes'] for k, v in reads.items()}, open(os.path.join(out, 'notes.json'), 'w'))
    log['done'] = True
    json.dump(log, open(os.path.join(out, 'log.json'), 'w'), default=float)
    print(f'{name} s{seed} DONE  ES epoch {best[1]}  {time.time() - t0:.0f}s', flush=True)


def pretrained(gpu):
    """P: pretrained basic-pitch (no training) -> runs/261211_exp/train/P/seed0/."""
    import torch
    from onsets_and_frames.basic_pitch_torch import BasicPitchTorch
    out = os.path.join(TRAIN_DIR, 'P', 'seed0')
    if os.path.isfile(os.path.join(out, 'log.json')):
        return
    os.makedirs(out, exist_ok=True)
    dev = f'cuda:{gpu}'
    model = BasicPitchTorch().to(dev)
    r = readout(model, L.load_test_hcqt(), dev)
    json.dump({'ES': r['notes'], 'ep20': r['notes'], 'ep60': r['notes']}, open(os.path.join(out, 'notes.json'), 'w'))
    ro = {k: dict({kk: vv for kk, vv in r.items() if kk != 'notes'}, epoch=0) for k in ('ES', 'ep20', 'ep60')}
    json.dump({'name': 'P', 'readouts': ro, 'done': True}, open(os.path.join(out, 'log.json'), 'w'), default=float)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('names', nargs='+', help='config names; each runs for every --seeds')
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--gpu', type=int, default=0)
    a = ap.parse_args()
    for n in a.names:
        if n == 'P':
            pretrained(a.gpu); continue
        for s in a.seeds:
            run(n, s, a.gpu)
