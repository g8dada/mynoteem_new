"""Exp 2 — alpha (the f0 weight in the DTW cost) as a LEARNED parameter. -> runs/261211_exp/exp2_alpha/

alpha only enters the E-step (DTW argmin), so the training loss has no gradient w.r.t. it, and optimising
it for the training loss would reward self-confirming labels. Three learning signals instead:

  α-G  one global scalar, learned by gradient through a differentiable (soft-)DTW: minimise the negative
       log-likelihood of the GROUND-TRUTH warping path on dev v1-5 (taps), evaluated on v6-20
  α-T  per-frame α_t = sigmoid(a + b·voicing_t + c·Yn-confidence_t), learned the same way (3 parameters)
  α-V  per verse, label-free: the α in {0, .1, ..., 1} that maximises the SOLEA match ratio (fraction of
       score onsets matched one-to-one to detected audio onsets, ε = 75 ms) — needs no GT at all

Objective (α-G, α-T): soft-DTW (γ = 0.1) expected alignment E = forward-backward over the full, 2x
down-sampled cost C_θ = (1−α)·C_Yn + α·C_f0; for each tapped note, expected audio time of its score frame;
loss = smooth-L1 (β = 50 ms) to the tap. Differentiable in θ, so α is learned by Adam on dev v1-5 only.
(First tried: NLL of the GT warping path. It decreases monotonically towards α = 0 at γ = 1 and 0.1,
disagreeing with onset accuracy, because it rewards matching the interpolated GT path everywhere,
not the onsets. Kept as the 'nll' landscape in learned.json.)
Usage: python exp2_alpha.py learn --gpu G ; python exp2_alpha.py screen
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import estep2 as E  # noqa: E402
import lib as L  # noqa: E402
import screen as S  # noqa: E402

C = L.C
OUT = os.path.join(L.EXP, 'exp2_alpha')
GAMMA, DS, ITERS, LR = 0.1, 2, 40, 0.15
BIG = 1e8


def frame_feats(stem, maps=None):
    """Per-frame inputs of α_t: pyin voicing prob and Yn confidence (max over keys)."""
    note, _, times = E.model_maps(stem, maps)
    _, v = E.f0_on(stem, times)
    return np.stack([np.nan_to_num(v), note.max(1)], 1).astype(np.float32)


def alpha_t_for(stem, params, maps=None):
    f = frame_feats(stem, maps)
    z = params['a'] + params.get('b', 0.0) * f[:, 0] + params.get('c', 0.0) * f[:, 1]
    return 1 / (1 + np.exp(-z))


def two_costs(stem):
    cfg0 = dict(feat='Yn', domain='chroma', alpha=0.0, gamma=0.0)
    cfg1 = dict(cfg0, alpha=1.0)
    Cn, tick_max, times = E.cost_matrix(stem, cfg0)
    Cf, _, _ = E.cost_matrix(stem, cfg1)
    return Cn, Cf, tick_max, times


def gt_path(stem, T, tick_max, times):
    """GT warping path (audio frame, score frame) between first and last tapped onset."""
    g = C.load_gt(stem)
    notes, _ = C.load_score(stem)
    xs = np.array([notes[i][0] / tick_max * (T - 1) for i in g['anchor_idx']])
    ts = np.interp(np.array(g['anchor_t']), times, np.arange(len(times)))
    j0, j1 = int(np.ceil(xs[0])), int(np.floor(xs[-1]))
    cols = np.arange(j0, j1 + 1)
    rows = np.round(np.interp(cols, xs, ts)).astype(int)
    rows = np.maximum.accumulate(rows)
    path = []
    for k, (j, i) in enumerate(zip(cols, rows)):
        if k:
            for ii in range(path[-1][0] + 1, i):
                path.append((ii, j - 1))
        path.append((i, j))
    return np.array(path)


def pool2(x, d):
    n, m = x.shape[0] // d * d, x.shape[1] // d * d
    return x[:n, :m].reshape(n // d, d, m // d, d).mean((1, 3))


def prep(stem, dev):
    import torch
    Cn, Cf, tick_max, times = two_costs(stem)
    T = len(Cn)
    p = gt_path(stem, T, tick_max, times)
    i0, i1, j0, j1 = p[:, 0].min(), p[:, 0].max(), p[:, 1].min(), p[:, 1].max()
    sub = lambda M: pool2(M[i0:i1 + 1, j0:j1 + 1], DS)  # noqa: E731
    Cn_s, Cf_s = sub(Cn), sub(Cf)
    n, m = Cn_s.shape
    q = np.unique(np.clip((p - [i0, j0]) // DS, 0, [n - 1, m - 1]), axis=0)
    # re-monotonise the down-sampled GT path into a connected step path
    q = q[np.lexsort((q[:, 0], q[:, 1]))]
    cells = [tuple(q[0])]
    for a, b in q[1:]:
        pa, pb = cells[-1]
        while (pa, pb) != (a, b):
            pa, pb = min(pa + 1, a) if pa < a else pa, min(pb + 1, b) if pb < b else pb
            cells.append((pa, pb))
    cells = np.array(cells)
    # force the path to start at (0,0) and end at (n-1,m-1) of the sub-matrix
    ff = frame_feats(stem)[i0:i1 + 1]
    ff = ff[:n * DS].reshape(n, DS, 2).mean(1)
    t = lambda x: torch.tensor(x, dtype=torch.float32, device=dev)  # noqa: E731
    return dict(Cn=t(Cn_s), Cf=t(Cf_s), ff=t(ff), cells=torch.tensor(cells, device=dev), n=n, m=m)


def soft_dtw(Cm, gamma):
    """Soft-DTW (steps (1,1),(1,0),(0,1), weight 1 = librosa default) by anti-diagonals. Returns R[n-1,m-1]."""
    import torch
    n, m = Cm.shape
    dev = Cm.device
    ii = torch.arange(n, device=dev)
    big = torch.full((n,), BIG, device=dev)
    D2 = big.clone()          # diagonal d-2, indexed by row i
    D1 = big.clone()          # diagonal d-1
    for d in range(0, n + m - 1):
        jj = d - ii
        valid = (jj >= 0) & (jj < m)
        c = Cm[ii, jj.clamp(0, m - 1)]
        up_left = torch.cat([big[:1], D2[:-1]])      # R[i-1, j-1]
        up = torch.cat([big[:1], D1[:-1]])           # R[i-1, j]
        left = D1                                    # R[i, j-1]
        stack = torch.stack([up_left, up, left])
        sm = -gamma * torch.logsumexp(-stack / gamma, 0)
        if d == 0:
            sm = torch.zeros_like(sm)
        new = torch.where(valid, c + sm, big)
        D2, D1 = D1, new
    return D1[n - 1]


def soft_align(Cm, gamma):
    """Soft-DTW forward (R) + Cuturi-Blondel backward recursion -> expected alignment E (prob. that cell (i,j)
    is on the path), both by anti-diagonals and fully differentiable w.r.t. Cm.
    Returns (Rfinal, Es) with Es[d, i] = E(i, d-i)."""
    import torch
    n, m = Cm.shape
    dev = Cm.device
    ii = torch.arange(n, device=dev)
    D = n + m - 1
    big = torch.full((n,), BIG, device=dev)
    Rl, Cl, Vl = [], [], []
    D2 = D1 = big
    for d in range(D):
        jj = d - ii
        valid = (jj >= 0) & (jj < m)
        c = torch.where(valid, Cm[ii, jj.clamp(0, m - 1)], torch.zeros((), device=dev))
        stack = torch.stack([torch.cat([big[:1], D2[:-1]]), torch.cat([big[:1], D1[:-1]]), D1])
        sm = -gamma * torch.logsumexp(-stack / gamma, 0) if d else torch.zeros(n, device=dev)
        new = torch.where(valid, c + sm, big)
        Rl.append(new); Cl.append(c); Vl.append(valid)
        D2, D1 = D1, new
    zero = torch.zeros(n, device=dev)
    sh = lambda x, fill: torch.cat([x[1:], torch.full((1,), fill, dtype=x.dtype, device=x.device)])  # noqa: E731   x[i+1]
    El = [None] * D
    El[D - 1] = (ii == n - 1).float()
    neg = torch.tensor(-1e4, device=dev)
    for d in range(D - 2, -1, -1):
        R0 = Rl[d]
        acc = zero
        # successor (i, j+1) on diag d+1 row i ; successor (i+1, j) on diag d+1 row i+1
        for E1, R1, C1, V1 in ((El[d + 1], Rl[d + 1], Cl[d + 1], Vl[d + 1]),
                               (sh(El[d + 1], 0.), sh(Rl[d + 1], BIG), sh(Cl[d + 1], 0.), sh(Vl[d + 1], False))):
            acc = acc + E1 * torch.exp(torch.where(V1, (R1 - R0 - C1) / gamma, neg))
        if d + 2 <= D - 1:              # successor (i+1, j+1) on diag d+2 row i+1
            E2, R2, C2, V2 = sh(El[d + 2], 0.), sh(Rl[d + 2], BIG), sh(Cl[d + 2], 0.), sh(Vl[d + 2], False)
            acc = acc + E2 * torch.exp(torch.where(V2, (R2 - R0 - C2) / gamma, neg))
        El[d] = torch.where(Vl[d], acc, zero)
    return Rl[-1][n - 1], torch.stack(El)


def onset_loss(params, d, mode):
    """Mean smooth-L1 (seconds) between the EXPECTED aligned onset of each tapped note and the tap."""
    import torch
    z = params['a'] + (params['b'] * d['ff'][:, 0] + params['c'] * d['ff'][:, 1] if mode == 'T' else 0.0)
    al = torch.sigmoid(z)
    al = al.reshape(-1, 1) if mode == 'T' else al
    Cm = (1 - al) * d['Cn'] + al * d['Cf']
    _, Es = soft_align(Cm, GAMMA)
    n = Cm.shape[0]
    ii = torch.arange(n, device=Cm.device).float()
    errs = []
    for j, tap in zip(d['tap_cols'], d['tap_frames']):
        idx = torch.arange(n, device=Cm.device) + j
        ok = idx < Es.shape[0]
        col = torch.where(ok, Es[idx.clamp(max=Es.shape[0] - 1), torch.arange(n, device=Cm.device)], torch.zeros((), device=Cm.device))
        exp_frame = (col * ii).sum() / (col.sum() + 1e-9)
        errs.append((exp_frame - tap) * DS / L.FPS)
    e = torch.stack(errs)
    return torch.nn.functional.smooth_l1_loss(e, torch.zeros_like(e), beta=0.05)


def prep_full(stem, dev):
    """Full (2x down-sampled) cost pair + tap positions, matching the real E-step's DTW."""
    import torch
    Cn, Cf, tick_max, times = two_costs(stem)
    T = len(Cn)
    g = C.load_gt(stem)
    notes, _ = C.load_score(stem)
    xs = np.array([notes[i][0] / tick_max * (T - 1) for i in g['anchor_idx']])
    ts = np.interp(np.array(g['anchor_t']), times, np.arange(T))
    ff = frame_feats(stem)
    n = T // DS
    ff = ff[:n * DS].reshape(n, DS, 2).mean(1)
    t = lambda x: torch.tensor(x, dtype=torch.float32, device=dev)  # noqa: E731
    return dict(Cn=t(pool2(Cn, DS)), Cf=t(pool2(Cf, DS)), ff=t(ff),
                tap_cols=[int(min(round(x / DS), n - 1)) for x in xs], tap_frames=t(ts / DS))


def nll(params, d, mode):
    """Path-likelihood objective (kept as a documented negative result: it prefers α -> 0)."""
    import torch
    z = params['a'] + (params['b'] * d['ff'][:, 0] + params['c'] * d['ff'][:, 1] if mode == 'T' else 0.0)
    al = torch.sigmoid(z)
    al = al.reshape(-1, 1) if mode == 'T' else al
    Cm = (1 - al) * d['Cn'] + al * d['Cf']
    gt = Cm[d['cells'][:, 0], d['cells'][:, 1]].sum()
    return (gt - soft_dtw(Cm, GAMMA)) / GAMMA / (d['n'] + d['m'])


def learn(gpu):
    import torch
    dev = f'cuda:{gpu}'
    os.makedirs(OUT, exist_ok=True)
    data = {s: prep_full(s, dev) for s in L.DEV}
    out = {}
    for mode in ('G', 'T'):
        a0 = float(np.log(.25 / .75))
        P = {k: torch.tensor(v, device=dev, requires_grad=True) for k, v in (('a', a0), ('b', 0.0), ('c', 0.0))}
        opt = torch.optim.Adam([P['a']] + ([P['b'], P['c']] if mode == 'T' else []), lr=LR)
        hist = []
        for it in range(ITERS):
            opt.zero_grad()
            loss = 0
            for dd in data.values():
                li = onset_loss(P, dd, mode) / len(data)
                li.backward(); loss += float(li)
            opt.step()
            hist.append(dict(it=it, loss=loss, **{k: float(v) for k, v in P.items()}))
            print(mode, it, hist[-1], flush=True)
        out[mode] = {'params': {k: float(v) for k, v in P.items()}, 'history': hist}
        if mode == 'G':
            out[mode]['alpha'] = float(1 / (1 + np.exp(-out[mode]['params']['a'])))
        json.dump(out, open(os.path.join(OUT, 'learned.json'), 'w'), indent=1)
    # objective landscapes for the global α: soft onset loss (used) and GT-path NLL (rejected)
    grid = np.linspace(0.0, 1.0, 11)
    land, land_nll = [], []
    pdata = {s: prep(s, dev) for s in L.DEV}
    with torch.no_grad():
        for g in grid:
            a = float(np.log(max(g, 1e-4) / max(1 - g, 1e-4)))
            P = {'a': torch.tensor(a, device=dev), 'b': torch.tensor(0., device=dev), 'c': torch.tensor(0., device=dev)}
            land.append(float(sum(onset_loss(P, d, 'G') for d in data.values()) / len(data)))
            land_nll.append(float(sum(nll(P, d, 'G') for d in pdata.values()) / len(pdata)))
            print('landscape', g, land[-1], land_nll[-1], flush=True)
    out['landscape'] = {'alpha': grid.tolist(), 'onset_loss': land, 'nll': land_nll}
    json.dump(out, open(os.path.join(OUT, 'learned.json'), 'w'), indent=1)


def alpha_v_for(stem, det='f0', eps=0.075, grid=np.round(np.arange(0, 1.01, .1), 2)):
    """Label-free per-verse α: maximise the SOLEA match ratio."""
    ev = E.detect_events(stem, det)
    best = (-1, 0.25)
    rows = []
    for a in grid:
        r = E.align(stem, dict(feat='Yn', domain='chroma', alpha=float(a), gamma=0.0))
        pit = [n[2] for n in r['notes']]
        mt = E.match_events([n[0] for n in r['notes']], pit, ev, eps, True)
        ratio = len(mt) / len(r['notes'])
        rows.append((float(a), ratio))
        if ratio > best[0] + 1e-9:
            best = (ratio, float(a))
    return best[1], rows


def _av(args):
    s, det = args
    return s, alpha_v_for(s, det)


def screen(det):
    from multiprocessing import Pool
    learned = json.load(open(os.path.join(OUT, 'learned.json')))
    pG, pT = learned['G']['params'], learned['T']['params']
    with Pool(14) as p:
        av = dict(p.map(_av, [(s, det) for s in L.GT + L.TRAIN + L.VAL]))
    json.dump({s: v for s, v in av.items()}, open(os.path.join(OUT, f'alpha_v_{det}.json'), 'w'))
    base = dict(feat='Yn', domain='chroma', gamma=0.0)
    funcs = {
        'α=.25 fixed (current)': lambda s: E.align(s, dict(base, alpha=0.25))['notes'],
        f"α-G learned global (α={learned['G']['alpha']:.2f})": lambda s: E.align(s, dict(base, alpha=learned['G']['alpha']))['notes'],
        'α-T learned per frame': lambda s: E.align(s, dict(base, alpha=0.25, alpha_t=alpha_t_for(s, pT)))['notes'],
        f'α-V per verse, label-free ({det} events)': lambda s: E.align(s, dict(base, alpha=av[s][0]))['notes'],
    }
    labs = S.run_variants(funcs)
    BASE = 'α=.25 fixed (current)'
    res, counts, sel = S.evaluate(labs, BASE)
    L.dump({'results': res, 'selected_on_dev': sel, 'learned': {k: learned[k]['params'] for k in ('G', 'T')},
            'alpha_v': {s: av[s][0] for s in av}}, os.path.join(OUT, 'screen.json'))
    S.figures(OUT, res, labs, BASE, 'Exp 2 — α as a learned parameter: label quality')
    S.pianorolls(OUT, labs, list(funcs), BASE, 'Exp 2 labels')
    fig_alpha(learned, av, pT)
    for n in res:
        h = res[n]['held-out v6-20']
        print(f"{n:45s} dev {res[n]['dev v1-5']['COn_F1']:.3f} held COn {h['COn_F1']:.3f} ≤100 {h['within_100']:.3f}")


def fig_alpha(learned, av, pT):
    plt = L.plt_setup()
    fig, axs = plt.subplots(2, 2, figsize=(16, 9))
    ax = axs[0, 0]
    la = learned['landscape']
    ax.plot(la['alpha'], np.array(la['onset_loss']) * 1000, 'o-', color='#2ca02c', label='soft onset loss (USED, left axis)')
    ax.axvline(learned['G']['alpha'], color='#d62728', ls='--', label=f"α-G learned = {learned['G']['alpha']:.2f}")
    ax.axvline(.25, color='#7f7f7f', ls=':', label='α = .25 (current)')
    ax.set_xlabel('global α'); ax.set_ylabel('soft onset loss on dev v1-5 (smooth-L1, ms)')
    ax2 = ax.twinx()
    ax2.plot(la['alpha'], la['nll'], 's--', color='#9467bd', ms=4, label='GT-path NLL (rejected, right axis)')
    ax2.set_ylabel('GT-path NLL', color='#9467bd'); ax2.grid(False)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8.5, loc='upper left')
    ax.set_title('objectives vs global α (dev v1-5)')
    ax = axs[0, 1]
    for m, c in (('G', '#d62728'), ('T', '#2ca02c')):
        ax.plot(np.array([h['loss'] for h in learned[m]['history']]) * 1000, color=c, label=f'α-{m}')
    ax.set_xlabel('Adam iteration'); ax.set_ylabel('soft onset loss (ms)'); ax.legend(); ax.set_title('learning curves (dev v1-5)')
    ax = axs[1, 0]
    a_gt = [av[s][0] for s in L.GT]; a_tr = [av[s][0] for s in L.TRAIN + L.VAL]
    ax.hist([a_tr, a_gt], bins=np.arange(-.05, 1.1, .1), label=['training verses', 'test song 1'], color=['#9ecae1', '#1f77b4'])
    ax.set_xlabel('α-V chosen per verse'); ax.set_ylabel('# verses'); ax.legend(); ax.set_title('α-V: label-free per-verse α')
    ax = axs[1, 1]
    s = f'{C.TEST_SONG}_verse_19'
    note, _, times = C.load_bp(s)
    at = alpha_t_for(s, pT)
    ax.plot(times, at, color='#2ca02c', lw=2.2, label='α-T(t)', zorder=3)
    ax.plot(times, frame_feats(s)[:, 0], color='#ff7f0e', lw=.5, alpha=.35, label='pyin voicing prob')
    ax.plot(times, frame_feats(s)[:, 1], color='#9467bd', lw=.5, alpha=.35, label='Yn max')
    ax.set_xlabel('time (s)'); ax.set_ylim(-.02, 1.02); ax.legend(fontsize=8, ncol=3)
    p = pT
    ax.set_title(f"α-T on verse 19: σ({p['a']:+.2f} {p['b']:+.2f}·voicing {p['c']:+.2f}·Yn-max)")
    fig.suptitle('Exp 2 — what was learned', fontsize=12)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, 'alpha_learned.png'), dpi=130); plt.close()


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['learn', 'screen'])
    ap.add_argument('--gpu', type=int, default=1)
    ap.add_argument('--det', default='f0')
    a = ap.parse_args()
    learn(a.gpu) if a.cmd == 'learn' else screen(a.det)
