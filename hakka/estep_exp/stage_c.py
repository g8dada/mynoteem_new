"""Stage C — does better labelling give a better AMT model?

Model: basic-pitch (torch port), note+onset heads trained, contour + HCQT front-end frozen.
Train: 122 verses of the 5 other songs (song 1 excluded).  Test: song 1 verses 1-5 (manual GT; song 1 never trained on).
Fixed for every run: 20 epochs, Adam 1e-3, batch 16, pos_weight 3 (tune_pw.py), labels in the SUNG octave,
exact basic-pitch frame times, no snapping (Stage A), decode = basic-pitch's own note decoder (onset .5 / frame .3).

  C0   pretrained, no adaptation
  C1   labels A1 (posteriorgram cost)                      no mask
  C2   labels A1                                           mask: drop bottom 30% FlexDTW reliability
  C3   labels A* (Stage A winner)                          no mask
  C4   labels A*                                           mask
  C5   C4, then 3 EM rounds: re-align with the UPDATED model's posteriorgram (+f0, same alpha),
       recompute reliability mask, train 10 more epochs each
  C4L  control for C5: C4 trained the same extra 30 epochs on its FIXED labels (no re-alignment)

Usage: python stage_c.py labels            # E-step labels for A1/A* (CPU, cached)
       python stage_c.py train --seed S    # all configs for one seed (one GPU)
       python stage_c.py report            # aggregate + figures
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = '/data/hakka/mynoteem_new'
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, '/data/hakka/basic-pitch')
import common as C  # noqa: E402
import reliability as R  # noqa: E402

OUT = os.path.join(C.OUT, 'stage_c')
FPS = C.SR / C.HOP                     # 86.13: frame rate inside a 2 s HCQT window
N_FRAMES, N_KEYS = 172, 88
EPOCHS, EM_EPOCHS, EM_ROUNDS = 20, 10, 3
PW, LR, BS = 3.0, 1e-3, 16   # pos_weight tuned on held-out training songs (tune_pw.py)
ONSET_T, FRAME_T = 0.5, 0.3


def stage_b_cfg():
    sb = json.load(open(os.path.join(C.OUT, 'stage_b', 'stage_b.json')))
    sa = json.load(open(os.path.join(C.OUT, 'stage_a', 'stage_a.json')))
    a = sa['A_star']
    alpha = float(a.split('=')[1]) if '=' in a else (1.0 if 'f0' in a else 0.0)
    return alpha, sb['mask']['L'], sb['mask']['eps'], 0.30


# ------------------------------------------------------------------ E-step --
def estep_one(args):
    stem, alpha, L, eps, note_map, onset_map, times = args
    r = C.align_verse(stem, alpha=alpha, note_map=note_map, onset_map=onset_map, times=times)
    rel = R.per_note(r['score_frames'], r['path'], R.path_reliability(r['C'], r['path'], L=L, eps=eps))
    return stem, [list(map(float, n)) for n in r['notes']], rel.tolist()


def estep(stems, alpha, L, eps, maps=None, workers=14):
    """maps: {stem: (note, onset, times)} from a trained model; None = pretrained basic-pitch."""
    jobs = [(s, alpha, L, eps) + ((maps[s]) if maps else (None, None, None)) for s in stems]
    with Pool(workers) as p:
        out = p.map(estep_one, jobs)
    return {s: {'notes': n, 'rel': r} for s, n, r in out}


def cmd_labels(_):
    os.makedirs(OUT, exist_ok=True)
    alpha, L, eps, _ = stage_b_cfg()
    for name, a in [('A1', 0.0), ('Astar', alpha)]:
        p = os.path.join(OUT, f'labels_{name}.json')
        if os.path.isfile(p):
            continue
        lab = estep(C.train_stems() + C.GT_STEMS, a, L, eps)
        json.dump(lab, open(p, 'w'))
        print(name, 'labels for', len(lab), 'verses', flush=True)


# ------------------------------------------------------------ data / train --
def rasterize(lab, stems, n_win, mask_on, drop_frac):
    """Per-window note/onset targets + frame mask. Dropped (unreliable) notes -> mask frames 0."""
    rel_all = np.concatenate([lab[s]['rel'] for s in stems])
    tau = np.quantile(rel_all, drop_frac) if mask_on else -np.inf
    NT, OT, MK = [], [], []
    for s, W in zip(stems, n_win):
        notes, rel = lab[s]['notes'], lab[s]['rel']
        for i in range(W):
            w0 = i * 1.0
            nt = np.zeros((N_FRAMES, N_KEYS), np.float32); ot = np.zeros_like(nt)
            mk = np.ones(N_FRAMES, np.float32)
            for (on, off, p), r in zip(notes, rel):
                a, b = (on - w0) * FPS, (off - w0) * FPS
                if b < 0 or a >= N_FRAMES:
                    continue
                ia, ib = max(0, int(round(a))), min(N_FRAMES, int(round(b)))
                if r < tau:
                    mk[max(0, int(round(a - 0.05 * FPS))):ib] = 0.0
                    continue
                k = int(p) - C.MIDI_LOW
                if 0 <= k < N_KEYS:
                    nt[ia:ib, k] = 1.0
                    if 0 <= int(round(a)) < N_FRAMES:
                        ot[int(round(a)), k] = 1.0
            NT.append(nt); OT.append(ot); MK.append(mk)
    return np.stack(NT), np.stack(OT), np.stack(MK), float(tau)


def load_hcqt(stems):
    H, n = [], []
    for s in stems:
        h = np.load(os.path.join(C.HCQT_DIR, f'{s}.npz'))['hcqt']
        H.append(h); n.append(len(h))
    return np.concatenate(H), n


def train(model, hcqt, nt, ot, mk, epochs, seed, dev):
    import torch
    import torch.nn.functional as F
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=LR)
    g = torch.Generator().manual_seed(seed)
    N = hcqt.shape[0]
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(N, generator=g)
        for i in range(0, N - BS + 1, BS):
            idx = perm[i:i + BS].to(dev)
            pred = model(hcqt[idx].float())
            m = mk[idx][..., None]
            loss = 0
            for key, tgt in (('note', nt[idx]), ('onset', ot[idx])):
                p = pred[key].clamp(1e-7, 1 - 1e-7)
                w = (1.0 + (PW - 1.0) * tgt) * m
                loss = loss + (F.binary_cross_entropy(p, tgt, reduction='none') * w).sum() / (m.sum() * N_KEYS + 1e-6)
            opt.zero_grad(); loss.backward(); opt.step()


def stitch(model, hcqt_np, dev):
    """Full-verse note/onset posteriorgram on a uniform grid (dt = 256/22050) from 2 s / 1 s-hop windows."""
    import torch
    model.eval()
    W = len(hcqt_np)
    T = int(round((W - 1) * FPS)) + N_FRAMES
    note = np.zeros((T, N_KEYS), np.float32); onset = np.zeros_like(note); cnt = np.zeros((T, 1), np.float32)
    with torch.no_grad():
        for i in range(0, W, 64):
            h = torch.from_numpy(hcqt_np[i:i + 64]).to(dev).float()
            o = model(h)
            for k in range(h.shape[0]):
                s = int(round((i + k) * FPS))
                note[s:s + N_FRAMES] += o['note'][k].cpu().numpy()
                onset[s:s + N_FRAMES] += o['onset'][k].cpu().numpy()
                cnt[s:s + N_FRAMES] += 1
    cnt = np.maximum(cnt, 1)
    return note / cnt, onset / cnt, np.arange(T) / FPS


def decode(note, onset, onset_t=ONSET_T, frame_t=FRAME_T):
    from basic_pitch.note_creation import output_to_notes_polyphonic
    ev = output_to_notes_polyphonic(note, onset, onset_thresh=onset_t, frame_thresh=frame_t,
                                    min_note_len=11, infer_onsets=True, max_freq=None, min_freq=None,
                                    melodia_trick=True)
    return [(s / FPS, e / FPS, int(p)) for s, e, p, _ in ev]


def score(est_by_stem):
    """Pooled COnP / COn (50 ms) vs the manual-anchored reference + recall on exact-GT notes."""
    import mir_eval
    tot = dict(tp_p=0, tp=0, nref=0, nest=0, tp_exact=0, n_exact=0)
    per = {}
    for s, est in est_by_stem.items():
        g = C.load_gt(s)
        ri = np.array([[a, b] for a, b, _ in g['ref']]); rp = mir_eval.util.midi_to_hz(np.array([p for _, _, p in g['ref']]))
        if est:
            ei = np.array([[a, max(b, a + 1e-3)] for a, b, _ in est]); ep = mir_eval.util.midi_to_hz(np.array([p for _, _, p in est]))
        else:
            ei = np.zeros((0, 2)); ep = np.zeros(0)
        mp = mir_eval.transcription.match_notes(ri, rp, ei, ep, onset_tolerance=0.05, offset_ratio=None)
        mo = mir_eval.transcription.match_note_onsets(ri, ei, onset_tolerance=0.05)
        ex = set(g['anchor_idx'])
        tp_exact = sum(1 for r, _ in mp if r in ex)
        per[s] = 2 * len(mp) / max(1, len(ri) + len(ei))
        tot['tp_p'] += len(mp); tot['tp'] += len(mo); tot['nref'] += len(ri); tot['nest'] += len(ei)
        tot['tp_exact'] += tp_exact; tot['n_exact'] += len(ex)
    f = lambda tp: 2 * tp / max(1, tot['nref'] + tot['nest'])  # noqa: E731
    return {'COnP_F1': f(tot['tp_p']), 'COn_F1': f(tot['tp']),
            'COnP_P': tot['tp_p'] / max(1, tot['nest']), 'COnP_R': tot['tp_p'] / max(1, tot['nref']),
            'exact_GT_recall': tot['tp_exact'] / max(1, tot['n_exact']),
            'n_est': tot['nest'], 'n_ref': tot['nref'], 'per_verse_COnP_F1': per}


def evaluate(model, test_hcqt, dev, sweep=False):
    maps = {s: stitch(model, h, dev) for s, h in test_hcqt.items()}
    res = score({s: decode(n, o) for s, (n, o, _) in maps.items()})
    if sweep:
        res['onset_sweep'] = {str(t): score({s: decode(n, o, onset_t=t) for s, (n, o, _) in maps.items()})['COnP_F1']
                              for t in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8)}
    return res


def label_acc(lab):
    """E-step label accuracy on the 5 GT verses (they are aligned but never trained on)."""
    e = np.concatenate([C.onset_errors(s, [n[0] for n in lab[s]['notes']]) for s in C.GT_STEMS])
    a = np.abs(e)
    return {'within_50': float((a <= .05).mean()), 'within_100': float((a <= .1).mean()),
            'median_abs_ms': float(np.median(a) * 1000)}


def cmd_train(args):
    import torch
    from onsets_and_frames.basic_pitch_torch import BasicPitchTorch
    dev = 'cuda'
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    alpha, L, eps, drop = stage_b_cfg()
    tr = C.train_stems()
    hc_np, n_win = load_hcqt(tr)
    hcqt = torch.from_numpy(hc_np).to(dev)
    test_hcqt = {s: np.load(os.path.join(C.HCQT_DIR, f'{s}.npz'))['hcqt'] for s in C.GT_STEMS}
    labs = {n: json.load(open(os.path.join(OUT, f'labels_{n}.json'))) for n in ('A1', 'Astar')}
    out_p = os.path.join(OUT, f'results_seed{args.seed}.json')
    res = json.load(open(out_p)) if os.path.isfile(out_p) else {}

    def save():
        json.dump(res, open(out_p, 'w'), indent=2, ensure_ascii=False)

    def to_gpu(*xs):
        return [torch.from_numpy(x).to(dev) for x in xs]

    if 'C0' not in res:
        res['C0'] = evaluate(BasicPitchTorch().to(dev), test_hcqt, dev, sweep=True); save()
        print('C0', res['C0']['COnP_F1'], flush=True)

    cfgs = {'C1': ('A1', False), 'C2': ('A1', True), 'C3': ('Astar', False), 'C4': ('Astar', True)}
    for name, (ln, mask) in cfgs.items():
        if name in res:
            continue
        nt, ot, mk, tau = rasterize(labs[ln], tr, n_win, mask, drop)
        nt, ot, mk = to_gpu(nt, ot, mk)
        model = BasicPitchTorch().to(dev); model.freeze_except_note_onset()
        train(model, hcqt, nt, ot, mk, EPOCHS, args.seed, dev)
        res[name] = evaluate(model, test_hcqt, dev, sweep=True)
        res[name]['mask_tau'] = tau; res[name]['masked_frame_frac'] = float(1 - mk.mean().item())
        save(); print(name, res[name]['COnP_F1'], flush=True)
        if name == 'C4':
            torch.save(model.state_dict(), os.path.join(OUT, f'C4_seed{args.seed}.pt'))

    if 'C5' not in res:
        # C4L control and C5 EM, both starting from the C4 model
        nt, ot, mk, _ = rasterize(labs['Astar'], tr, n_win, True, drop)
        nt, ot, mk = to_gpu(nt, ot, mk)
        ctl = BasicPitchTorch().to(dev); ctl.load_state_dict(torch.load(os.path.join(OUT, f'C4_seed{args.seed}.pt')))
        ctl.freeze_except_note_onset()
        res['C4L'] = {'rounds': [{'COnP_F1': res['C4']['COnP_F1'], 'COn_F1': res['C4']['COn_F1']}]}
        for rd in range(EM_ROUNDS):
            train(ctl, hcqt, nt, ot, mk, EM_EPOCHS, args.seed + 100 + rd, dev)
            ev = evaluate(ctl, test_hcqt, dev)
            res['C4L']['rounds'].append({'COnP_F1': ev['COnP_F1'], 'COn_F1': ev['COn_F1']})
            print('C4L round', rd + 1, ev['COnP_F1'], flush=True)
        save()

        em = BasicPitchTorch().to(dev); em.load_state_dict(torch.load(os.path.join(OUT, f'C4_seed{args.seed}.pt')))
        em.freeze_except_note_onset()
        rounds = [{'COnP_F1': res['C4']['COnP_F1'], 'COn_F1': res['C4']['COn_F1'],
                   'label_acc_GT': label_acc(labs['Astar'])}]
        all_hc = {s: np.load(os.path.join(C.HCQT_DIR, f'{s}.npz'))['hcqt'] for s in C.GT_STEMS}
        for rd in range(EM_ROUNDS):
            maps = {s: stitch(em, hc_np[sum(n_win[:k]):sum(n_win[:k + 1])], dev) for k, s in enumerate(tr)}
            maps.update({s: stitch(em, h, dev) for s, h in all_hc.items()})
            lab = estep(tr + C.GT_STEMS, alpha, L, eps, maps=maps)
            nt, ot, mk, _ = rasterize(lab, tr, n_win, True, drop)
            nt, ot, mk = to_gpu(nt, ot, mk)
            train(em, hcqt, nt, ot, mk, EM_EPOCHS, args.seed + 100 + rd, dev)
            ev = evaluate(em, test_hcqt, dev)
            rounds.append({'COnP_F1': ev['COnP_F1'], 'COn_F1': ev['COn_F1'], 'label_acc_GT': label_acc(lab)})
            print('C5 round', rd + 1, rounds[-1], flush=True)
        res['C5'] = {'rounds': rounds, **ev}
        save()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['labels', 'train'])
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    {'labels': cmd_labels, 'train': cmd_train}[a.cmd](a)
