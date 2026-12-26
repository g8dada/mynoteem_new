"""Train one refiner configuration with one seed, evaluate on song 1 v1-20.

python hakka/exp261221/train.py --name A2-N --arch time --mode N --layers 2 --losses dtw --seed 0
  --arch   none | conv | time | pitch | axial     (none = A0: no training, pretrained evaluation only)
  --losses comma list of dtw,hist,count,nv,mono   (anchor is always on)
  --no-aug only the #0 audio (Stage C1)
Outputs runs/261221_attention/runs/<name>/seed<k>/{result.json, history.json, model.pt, test_maps.npz}
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib as L  # noqa: E402



def load_cache(stems, shifts):
    d = {}
    for s in stems:
        for sh in shifts:
            z = np.load(L.bp_path(s, sh))
            d[(s, sh)] = (z['note'].astype(np.float16), z['onset'].astype(np.float16))
    return d


def dur_of(s):
    m = L.manifest(); song, v = L.parse_stem(s)
    return float(m[(m.song == song) & (m.verse == v)].dur.iloc[0])


def compute_losses(args, model, yn, yo, s, sh, kappa, torch):
    yn2, yo2 = model(yn[None], yo[None])
    yn2, yo2 = yn2[0], yo2[0]
    notes = L.score_notes(s, sh)
    out = {}
    O = None
    for l in args.losses:
        if l == 'dtw':
            out['dtw'] = L.loss_dtw(yn2, notes, yo2 if args.mode == 'NO' else None)
        elif l == 'hist':
            out['hist'] = L.loss_hist(yn2, notes)
        elif l in ('count', 'nv'):
            O = L.onset_strength(yn2, yo2, args.mode) if O is None else O
            out[l] = L.loss_count(O, notes, kappa) if l == 'count' else L.loss_nv(O, notes, dur_of(s))
        elif l == 'mono':
            out['mono'] = L.loss_mono(yn2)
    out['anchor'] = L.loss_anchor(yn2, yn, yo2 if args.mode == 'NO' else None, yo if args.mode == 'NO' else None)
    return out


def total(out, norm, lam):
    return sum(v / norm[k] for k, v in out.items() if k != 'anchor') + lam * out['anchor']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True); ap.add_argument('--arch', default='time')
    ap.add_argument('--mode', default='N'); ap.add_argument('--layers', type=int, default=2)
    ap.add_argument('--losses', default='dtw'); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=40); ap.add_argument('--patience', type=int, default=6)
    ap.add_argument('--lr', type=float, default=5e-4); ap.add_argument('--accum', type=int, default=4)
    ap.add_argument('--no-aug', action='store_true'); ap.add_argument('--lam', type=float, default=0.1); ap.add_argument('--gpu', default='0')
    args = ap.parse_args()
    args.losses = [x for x in args.losses.split(',') if x]
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    import torch
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    dev = torch.device('cuda')
    out_dir = os.path.join(L.OUT, 'runs', args.name, f'seed{args.seed}')
    os.makedirs(out_dir, exist_ok=True)
    T = lambda a: torch.from_numpy(np.asarray(a, np.float32)).to(dev)  # noqa: E731

    test = load_cache(L.GT, [0])
    if args.arch == 'none':
        est = {s: L.decode(test[(s, 0)][0].astype(np.float32), test[(s, 0)][1].astype(np.float32)) for s in L.GT}
        cnt = L.counts(est)
        L.dump(dict(args=vars(args), counts=cnt, all20=L.pool(cnt, L.GT), held=L.pool(cnt, L.HELD),
                    dev=L.pool(cnt, L.GT[:5])), os.path.join(out_dir, 'result.json'))
        return

    train, val = L.split_stems('train'), L.split_stems('val')
    shifts = [0] if args.no_aug else L.SHIFTS
    t0 = time.time()
    tr = load_cache(train, shifts); va = load_cache(val, [0])
    print(f'cache loaded {time.time() - t0:.0f}s  train {len(train)}x{len(shifts)}  val {len(val)}', flush=True)

    model = build = L.build_model({'conv': 'conv', 'time': 'time', 'pitch': 'pitch', 'axial': 'axial'}[args.arch],
                                  args.mode, n_layers=args.layers).to(dev)
    n_par = sum(p.numel() for p in model.parameters())

    # kappa: onset mass per decoded pretrained note (score-free calibration of the soft count)
    rng = np.random.default_rng(123)
    calib = [train[i] for i in rng.choice(len(train), 40, replace=False)]
    with torch.no_grad():
        num, den = 0.0, 0
        for s in calib:
            yn, yo = tr[(s, 0)]
            O = L.onset_strength(T(yn), T(yo), args.mode)
            num += float(O.sum()); den += len(L.decode(yn.astype(np.float32), yo.astype(np.float32)))
        kappa = num / max(1, den)
        # loss normalisation: each term / |its value at init| on the calibration verses
        model.eval()
        acc = {}
        for s in calib:
            for k, v in compute_losses(args, model, T(tr[(s, 0)][0]), T(tr[(s, 0)][1]), s, 0, kappa, torch).items():
                acc.setdefault(k, []).append(float(v))
        norm = {k: max(abs(np.mean(v)), 1e-6) for k, v in acc.items()}
    print('kappa', kappa, 'norm', norm, 'params', n_par, flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    hist = []
    best, best_ep, bad = np.inf, -1, 0
    for ep in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(len(train))
        agg = {}
        opt.zero_grad()
        t0 = time.time()
        for i, j in enumerate(order, 1):
            s = train[j]; sh = int(rng.choice(shifts))
            yn, yo = tr[(s, sh)]
            out = compute_losses(args, model, T(yn), T(yo), s, sh, kappa, torch)
            loss = total(out, norm, args.lam)
            (loss / args.accum).backward()
            for k, v in out.items():
                agg.setdefault(k, []).append(float(v))
            agg.setdefault('total', []).append(float(loss))
            if i % args.accum == 0 or i == len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); opt.zero_grad()
        model.eval()
        vagg = {}
        with torch.no_grad():
            for s in val:
                yn, yo = va[(s, 0)]
                out = compute_losses(args, model, T(yn), T(yo), s, 0, kappa, torch)
                for k, v in out.items():
                    vagg.setdefault(k, []).append(float(v))
                vagg.setdefault('total', []).append(float(total(out, norm, args.lam)))
        h = dict(epoch=ep, train={k: float(np.mean(v)) for k, v in agg.items()},
                 val={k: float(np.mean(v)) for k, v in vagg.items()}, sec=time.time() - t0)
        hist.append(h)
        print(f"ep{ep:02d} train {h['train']['total']:.4f} val {h['val']['total']:.4f} "
              + ' '.join(f"{k}={v:.4f}" for k, v in h['val'].items() if k != 'total') + f" {h['sec']:.0f}s", flush=True)
        if h['val']['total'] < best - 1e-5:
            best, best_ep, bad = h['val']['total'], ep, 0
            torch.save(model.state_dict(), os.path.join(out_dir, 'model.pt'))
        else:
            bad += 1
            if bad >= args.patience:
                break
        L.dump(dict(history=hist, best_epoch=best_ep, norm=norm, kappa=kappa), os.path.join(out_dir, 'history.json'))
    L.dump(dict(history=hist, best_epoch=best_ep, norm=norm, kappa=kappa), os.path.join(out_dir, 'history.json'))

    # ---- test (best val epoch)
    model.load_state_dict(torch.load(os.path.join(out_dir, 'model.pt'), weights_only=True))
    model.eval()
    maps, est = {}, {}
    with torch.no_grad():
        for s in L.GT:
            yn, yo = test[(s, 0)]
            yn2, yo2 = model(T(yn)[None], T(yo)[None])
            n2, o2 = yn2[0].cpu().numpy(), yo2[0].cpu().numpy()
            maps[s + '|note'] = n2.astype(np.float16)
            if args.mode == 'NO':
                maps[s + '|onset'] = o2.astype(np.float16)
            est[s] = L.decode(n2, o2)
    np.savez_compressed(os.path.join(out_dir, 'test_maps.npz'), **maps)
    cnt = L.counts(est)
    res = dict(args=vars(args), best_epoch=best_ep, params=n_par, counts=cnt, all20=L.pool(cnt, L.GT),
               held=L.pool(cnt, L.HELD), dev=L.pool(cnt, L.GT[:5]), est={s: e for s, e in est.items()})
    L.dump(res, os.path.join(out_dir, 'result.json'))
    print('TEST all20', {k: round(v, 4) for k, v in res['all20'].items()}, flush=True)


if __name__ == '__main__':
    main()
