"""Collect results + make every PNG of DESIGN.md §4.

python hakka/exp261221/summarize.py table            # print/save summary.json (all configs found)
python hakka/exp261221/summarize.py stage A|B|C      # summary bars + forest etc. for that stage
python hakka/exp261221/summarize.py per <ID>         # per-experiment figures
python hakka/exp261221/summarize.py global           # pr_scatter, notecount_ratio, per_verse_dCOn, data_audit
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lib as L  # noqa: E402
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location('lib261211', os.path.join(L.ROOT, 'hakka', 'exp261211', 'lib.py'))
L11 = importlib.util.module_from_spec(_spec)      # 261211 piano-roll + font helpers; shares the patched `common`
_spec.loader.exec_module(L11)
VERSES = ('03', '08', '15')
REF = {'COn_F1': 0.4110, 'COnP_F1': 0.2892}       # 261211 SOL_match, all 20 verses, seed mean
SUM = os.path.join(L.OUT, 'summary')
STAGES = {'A': ['A0', 'A1-N', 'A1-NO', 'A2-N', 'A2-NO', 'A3-N', 'A3-NO', 'A4-N', 'A4-NO', 'A5a', 'A5b'],
          'B': ['A0', 'B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B-best-NO'],
          'C': ['A0', 'C2', 'C1']}
DESC = {'A0': 'no refiner', 'A1': 'conv only', 'A2': 'time attn', 'A3': 'pitch attn', 'A4': 'axial attn',
        'B1': 'DTW', 'B2': 'hist', 'B3': 'count', 'B4': 'DTW+hist', 'B5': 'DTW+NV', 'B6': 'DTW+hist+NV',
        'B7': 'B6+mono', 'B-best-NO': 'best B, mode NO', 'C1': 'no pitch-shift aug', 'C2': '±5 aug (=best B)'}


def plt_():
    return L11.plt_setup()


def mode_color(n):
    if n == 'A0':
        return '#7f7f7f'
    rs = results(alias(n))
    return '#c97b2a' if rs and rs[0]['args'].get('mode') == 'NO' else '#3b6ea8'


def results(name):
    out = []
    for f in sorted(glob.glob(os.path.join(L.OUT, 'runs', name, 'seed*', 'result.json'))):
        out.append(json.load(open(f)))
    return out


def alias(name):
    """B1 = Stage A mode-N winner, C2 = Stage B winner: stored as links in summary/aliases.json."""
    p = os.path.join(SUM, 'aliases.json')
    a = json.load(open(p)) if os.path.isfile(p) else {}
    return a.get(name, name)


def stats(name):
    rs = results(alias(name))
    if not rs:
        return None
    o = {'n': len(rs), 'counts': [r['counts'] for r in rs]}
    for sub in ('all20', 'held', 'dev'):
        for k in ('COn_F1', 'COnP_F1', 'COn_P', 'COn_R', 'count_ratio'):
            v = [r[sub][k] for r in rs]
            o[f'{sub}_{k}'] = (float(np.mean(v)), float(np.std(v)), v)
    o['dev_score'] = (o['dev_COn_F1'][0] + o['dev_COnP_F1'][0]) / 2
    o['best_epoch'] = [r.get('best_epoch') for r in rs]
    return o


def label(n):
    base = n.split('-')[0] if not n.startswith('B-best') else n
    mode = n.split('-')[1] if n.count('-') == 1 and not n.startswith('B-best') else ''
    d = DESC.get(base, DESC.get(n, ''))
    if n in ('A5a', 'A5b'):
        a = json.load(open(os.path.join(SUM, 'aliases.json'))).get(n + '_desc', '')
        d = a
    return f'{n}\n{d}' + (f' ({mode})' if mode else '')


# ------------------------------------------------------------------ stage figures --
def stage_figs(st):
    plt = plt_()
    names = [n for n in STAGES[st] if stats(n)]
    S = {n: stats(n) for n in names}
    a0 = S['A0']
    for metric, ref in (('COn_F1', REF['COn_F1']), ('COnP_F1', REF['COnP_F1'])):
        fig, ax = plt.subplots(figsize=(1.25 * len(names) + 3, 4.6))
        x = np.arange(len(names))
        cols = [mode_color(n) for n in names]
        m = [S[n][f'all20_{metric}'][0] * 100 for n in names]
        ax.bar(x, m, color=cols, alpha=.8, width=.65)
        for i, n in enumerate(names):
            v = np.array(S[n][f'all20_{metric}'][2]) * 100
            ax.plot(np.full(len(v), i) + np.linspace(-.12, .12, len(v)), v, 'o', color='k', ms=3.5, zorder=3)
            ax.text(i, m[i] + .6, f'{m[i]:.1f}', ha='center', fontsize=9)
        ax.axhline(a0[f'all20_{metric}'][0] * 100, color='#7f7f7f', ls='--', lw=1.2, label='A0 pretrained')
        ax.axhline(ref * 100, color='#2ca02c', ls=':', lw=1.5, label='261211 SOL_match (fine-tuned basic-pitch)')
        ax.set_xticks(x); ax.set_xticklabels([label(n) for n in names], fontsize=8.5)
        ax.set_ylabel(f'{metric.replace("_", " ")} (%)  — song 1, v1–20')
        lo = min(min(m), a0[f'all20_{metric}'][0] * 100, ref * 100)
        ax.set_ylim(max(0, lo - 8), max(max(m), ref * 100) + 4)
        ax.legend(fontsize=8.5, loc='lower right')
        ax.set_title(f'Stage {st}: {metric.replace("_", " ")}   (bar = mean of 3 seeds, dots = seeds; '
                     f'blue = mode N, orange = mode NO)', fontsize=10, loc='left')
        plt.tight_layout(); plt.savefig(os.path.join(SUM, f'{st}_{metric.split("_")[0]}.png'), dpi=130); plt.close()


def forest():
    plt = plt_()
    names = [n for st in 'ABC' for n in STAGES[st] if n != 'A0' and stats(n)]
    names = list(dict.fromkeys(names))
    a0 = stats('A0')
    for metric in ('COn_F1', 'COnP_F1'):
        rows = []
        for n in names:
            b = L.boot_diff(stats(n)['counts'], a0['counts'], L.GT, metric)
            rows.append((n, b))
        fig, ax = plt.subplots(figsize=(7.5, .42 * len(rows) + 1.4))
        for i, (n, b) in enumerate(rows[::-1]):
            sig = not (b['lo'] <= 0 <= b['hi'])
            c = '#1f77b4' if b['diff'] > 0 else '#d62728'
            ax.plot([b['lo'] * 100, b['hi'] * 100], [i, i], color=c, lw=2, alpha=.9 if sig else .35)
            ax.plot(b['diff'] * 100, i, 'o', color=c, ms=6, alpha=.9 if sig else .45)
            ax.text(max(b['hi'] * 100, 0) + .3, i, f"{b['diff'] * 100:+.1f}{' *' if sig else ''}", va='center', fontsize=8.5)
        ax.axvline(0, color='k', lw=.8)
        ax.set_yticks(range(len(rows))); ax.set_yticklabels([n for n, _ in rows[::-1]])
        ax.set_xlabel(f'Δ {metric.replace("_", " ")} vs A0 (points, 95% paired bootstrap over 20 verses)')
        ax.set_title(f'{metric.replace("_", " ")}: change vs pretrained   (* = CI excludes 0)', fontsize=10, loc='left')
        plt.tight_layout(); plt.savefig(os.path.join(SUM, f'forest_{metric.split("_")[0]}.png'), dpi=130); plt.close()


def global_figs():
    plt = plt_()
    names = list(dict.fromkeys(n for st in 'ABC' for n in STAGES[st] if stats(n)))
    S = {n: stats(n) for n in names}
    # precision vs recall
    fig, ax = plt.subplots(figsize=(7.5, 6))
    pts = {}   # aliases (B1, B-best-NO, C2) share a point with their source run: one label per point
    for n in names:
        p, r = S[n]['all20_COn_P'][0] * 100, S[n]['all20_COn_R'][0] * 100
        pts.setdefault((round(r, 3), round(p, 3)), []).append(n)
    placed = []
    for (r, p), ns in sorted(pts.items(), key=lambda t: -t[0][1]):
        ax.plot(r, p, 'o', color=mode_color(ns[0]), ms=7)
        dy = 4
        while any(abs(r - r2) < 2.5 and abs((p + dy * .08) - p2) < .35 for r2, p2 in placed):
            dy -= 7          # push the label down until it no longer overlaps a placed one
        placed.append((r, p + dy * .08))
        ax.annotate(' = '.join(ns), (r, p), textcoords='offset points', xytext=(5, dy), fontsize=8)
    ax.set_xlabel('COn recall (%)'); ax.set_ylabel('COn precision (%)')
    ax.set_title('COn precision vs recall (song 1, v1–20, seed mean)\nblue = mode N, orange = mode NO', fontsize=10, loc='left')
    lim = ax.get_xlim() + ax.get_ylim()
    ax.plot([0, 100], [0, 100], color='#ccc', lw=.8, zorder=0); ax.set_xlim(lim[0], lim[1]); ax.set_ylim(lim[2], lim[3])
    plt.tight_layout(); plt.savefig(os.path.join(SUM, 'pr_scatter.png'), dpi=130); plt.close()
    # note count ratio
    fig, ax = plt.subplots(figsize=(1.0 * len(names) + 2, 4))
    v = [S[n]['all20_count_ratio'][0] for n in names]
    ax.bar(range(len(names)), v, color=['#7f7f7f' if n == 'A0' else '#3b6ea8' for n in names], alpha=.8)
    for i, x in enumerate(v):
        ax.text(i, x + .02, f'{x:.2f}', ha='center', fontsize=8.5)
    ax.axhline(1, color='k', lw=1, ls='--')
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=45, ha='right', fontsize=9)
    ax.set_ylabel('# transcribed notes / # GT notes')
    ax.set_title('Note-count ratio (1 = as many notes as the GT; >1 = extra notes, e.g. melisma)', fontsize=10, loc='left')
    plt.tight_layout(); plt.savefig(os.path.join(SUM, 'notecount_ratio.png'), dpi=130); plt.close()
    # per-verse ΔCOn
    a0 = S['A0']
    M = np.zeros((len(names) - 1, 20))
    for i, n in enumerate([n for n in names if n != 'A0']):
        for j, s in enumerate(L.GT):
            f = np.mean([L.pool(c, [s])['COn_F1'] for c in S[n]['counts']])
            M[i, j] = (f - L.pool(a0['counts'][0], [s])['COn_F1']) * 100
    fig, ax = plt.subplots(figsize=(12, .38 * len(M) + 1.6))
    lim = np.abs(M).max()
    im = ax.imshow(M, cmap='RdBu', vmin=-lim, vmax=lim, aspect='auto')
    ax.set_yticks(range(len(M))); ax.set_yticklabels([n for n in names if n != 'A0'], fontsize=9)
    ax.set_xticks(range(20)); ax.set_xticklabels([f'v{i}' for i in range(1, 21)], fontsize=8.5)
    ax.axvline(4.5, color='k', lw=1)
    plt.colorbar(im, label='Δ COn F1 vs A0 (points)')
    ax.set_title('Per-verse COn F1 change vs pretrained (seed mean; v1–5 = selection verses | v6–20 held out)', fontsize=10, loc='left')
    plt.tight_layout(); plt.savefig(os.path.join(SUM, 'per_verse_dCOn.png'), dpi=130); plt.close()


def data_audit():
    import pandas as pd
    plt = plt_()
    m = L.manifest().copy()
    bt = []
    for r in m.itertuples():
        a = L.score_notes(L.stem(r.song, r.verse))
        bt.append(float((a[:, 0] + a[:, 1]).max()))
    m['spb'] = m.dur / np.array(bt)
    m['rel'] = m.spb / m.groupby('song').spb.transform('median')
    songs = sorted(m.song.unique(), key=lambda s: int(s.split('_')[0]))
    col = {'train': '#3b6ea8', 'val': '#c97b2a', 'test': '#2ca02c', 'excluded': '#d62728'}
    fig, ax = plt.subplots(figsize=(13, 6))
    for i, s in enumerate(songs):
        g = m[m.song == s]
        for k, (r, sp) in enumerate(zip(g.itertuples(), g.rel)):
            ax.plot(i + (k - len(g) / 2) * .025, sp, 'o', color=col[r.split], ms=4.5)
    ax.axhline(1, color='k', lw=.8)
    ax.set_xticks(range(len(songs))); ax.set_xticklabels([s.split('_')[0] + ' ' + s.split('_')[1][-6:] for s in songs], rotation=40, ha='right', fontsize=8.5)
    ax.set_ylabel('seconds per sung beat / song median')
    for k, c in col.items():
        ax.plot([], [], 'o', color=c, label=k)
    ax.legend(fontsize=9)
    ax.set_title('Dataset audit: tempo consistency of each verse (audio duration ÷ score beats, rests trimmed). '
                 'Outliers = audio/score mismatch.', fontsize=10, loc='left')
    plt.tight_layout(); plt.savefig(os.path.join(SUM, 'data_audit.png'), dpi=130); plt.close()


# -------------------------------------------------------------- per-experiment figures --
def per_exp(name):
    import torch
    plt = plt_()
    real = alias(name)
    d = os.path.join(L.OUT, name)
    os.makedirs(d, exist_ok=True)
    rs = results(real)
    if not rs or rs[0]['args']['arch'] == 'none':
        return
    args = rs[0]['args']
    mp = np.load(os.path.join(L.OUT, 'runs', real, 'seed0', 'test_maps.npz'))
    for v in VERSES:
        s = L.stem(L.TEST_SONG, v)
        z = np.load(L.bp_path(s, 0))
        yn, yo = z['note'], z['onset']
        yn2 = mp[s + '|note'].astype(np.float32)
        t = L.frame_times(len(yn))
        g = L.C.load_gt(s)
        ps = [p for _, _, p in g['ref']]
        lo, hi = min(ps) - 7, max(ps) + 7
        ext = [t[0], t[-1], 20.5, 108.5]

        def heat(M, fn, title, cmap='magma', vmin=0, vmax=1, gt=True, clabel='activation'):
            fig, ax = plt.subplots(figsize=(15, 4.2))
            im = ax.imshow(M.T, origin='lower', aspect='auto', cmap=cmap, vmin=vmin, vmax=vmax, extent=ext, interpolation='nearest')
            if gt:
                for a, b, p in g['ref']:
                    ax.add_patch(plt.Rectangle((a, p - .5), b - a, 1, fill=False, ec='#4fc3f7', lw=.9))
            ax.set_ylim(lo, hi); ax.set_xlabel('time (s)'); ax.set_ylabel('MIDI')
            plt.colorbar(im, ax=ax, label=clabel, pad=.01)
            ax.set_title(title, fontsize=10.5, loc='left')
            plt.tight_layout(); plt.savefig(os.path.join(d, fn), dpi=120); plt.close()
        heat(yn, f'yn_v{v}.png', f'{name} · v{v} · Yn (pretrained basic-pitch note activation)   blue boxes = GT notes')
        heat(yn2, f'ynp_v{v}.png', f"{name} · v{v} · Yn' (refined, seed 0)   blue boxes = GT notes")
        dl = yn2 - yn
        m_ = max(np.abs(dl).max(), 1e-3)
        heat(dl, f'delta_n_v{v}.png', f"{name} · v{v} · Yn' − Yn   (red = raised, blue = lowered)", cmap='RdBu_r',
             vmin=-m_, vmax=m_, clabel="Yn' − Yn")
        if args['mode'] == 'NO':
            yo2 = mp[s + '|onset'].astype(np.float32)
            heat(yo, f'yo_v{v}.png', f'{name} · v{v} · Yo (pretrained onset activation)')
            heat(yo2, f'yop_v{v}.png', f"{name} · v{v} · Yo' (refined onset, seed 0)")
            dl = yo2 - yo; m_ = max(np.abs(dl).max(), 1e-3)
            heat(dl, f'delta_o_v{v}.png', f"{name} · v{v} · Yo' − Yo", cmap='RdBu_r', vmin=-m_, vmax=m_, clabel="Yo' − Yo")
        # piano roll: pretrained vs refined
        pre = L.decode(yn, yo)
        ref = [tuple(x) for x in rs[0]['est'][s]]
        L11.pianoroll_figure(os.path.join(d, f'roll_v{v}.png'), s,
                             [('A0 pretrained', pre, '#7f7f7f'), (f'{name} refined (seed 0)', ref, '#3b6ea8')],
                             f'{name} · song 1 v{v}: transcription before / after the refiner')
        # histogram
        if any(x in args['losses'] for x in ('hist',)):
            notes = L.score_notes(s)
            hx = np.zeros(88)
            for _, du, p in notes:
                hx[int(p) - 21] += du
            fig, ax = plt.subplots(figsize=(10, 3.8))
            mid = np.arange(21, 109)
            for k, (h, c, lab) in enumerate([(yn.sum(0), '#7f7f7f', 'Yn'), (yn2.sum(0), '#3b6ea8', "Yn'"), (hx, '#2ca02c', 'XML (note values)')]):
                ax.bar(mid + (k - 1) * .28, h / h.sum(), width=.28, color=c, label=lab)
            ax.set_xlim(lo, hi); ax.set_xlabel('MIDI'); ax.set_ylabel('share of frames / beats'); ax.legend()
            ax.set_title(f'{name} · v{v} · frame-level pitch histogram', fontsize=10.5, loc='left')
            plt.tight_layout(); plt.savefig(os.path.join(d, f'hist_v{v}.png'), dpi=120); plt.close()
        if args['arch'] in ('time', 'pitch', 'axial'):
            attn_fig(name, real, args, s, v, yn, yo, g, d, plt)
    loss_fig(name, real, d, plt)


def attn_fig(name, real, args, s, v, yn, yo, g, d, plt):
    import torch
    model = L.build_model(args['arch'], args['mode'], n_layers=args['layers'])
    model.load_state_dict(torch.load(os.path.join(L.OUT, 'runs', real, 'seed0', 'model.pt'), map_location='cpu', weights_only=True))
    model.eval()
    t = L.frame_times(len(yn))
    # melisma window: 6 s with the most interpolated (= untapped melisma) GT onsets
    on = np.array([a for (a, _, _), it in zip(g['ref'], g['interp']) if it])
    starts = np.arange(0, max(t[-1] - 6, 0.1), .5)
    w0 = starts[np.argmax([((on >= a) & (on < a + 6)).sum() for a in starts])] if len(on) else 0
    i0, i1 = np.searchsorted(t, w0), np.searchsorted(t, w0 + 6)
    with torch.no_grad():
        Yn = torch.tensor(yn)[None]; Yo = torch.tensor(yo)[None]
        h = model.stem(torch.stack([Yn, Yo], 1))
        blk = model.blocks[0]
        if hasattr(blk, 'pe') is False and hasattr(blk, 'inp') and blk.inp.in_features == 16 * 88:   # time attention
            B, Cc, T, P = h.shape
            z = blk.inp(h.permute(0, 2, 1, 3).reshape(B, T, Cc * P))
            import math
            pos = torch.arange(T, dtype=torch.float32)[:, None]
            dt = z.shape[-1]
            div = torch.exp(torch.arange(0, dt, 2).float() * (-math.log(10000.0) / dt))
            pe = torch.zeros(T, dt); pe[:, 0::2] = torch.sin(pos * div); pe[:, 1::2] = torch.cos(pos * div)
            x = blk.enc.norm1(z + pe)
            _, A = blk.enc.self_attn(x, x, x, need_weights=True, average_attn_weights=True)
            A = A[0, i0:i1, :].numpy()
            fig, axs = plt.subplots(2, 1, figsize=(10, 10), gridspec_kw=dict(height_ratios=[1, 3]), sharex=False)
            axs[0].imshow(yn[i0:i1].T, origin='lower', aspect='auto', cmap='magma', extent=[t[i0], t[i1 - 1], 20.5, 108.5])
            ps = [p for _, _, p in g['ref']]
            axs[0].set_ylim(min(ps) - 5, max(ps) + 5)
            for a, b, p in g['ref']:
                if w0 <= a < w0 + 6:
                    axs[0].add_patch(plt.Rectangle((a, p - .5), b - a, 1, fill=False, ec='#4fc3f7', lw=1))
            axs[0].set_title(f'{name} · v{v} · melisma window {w0:.1f}–{w0 + 6:.1f} s: Yn (blue boxes = GT notes)', fontsize=10, loc='left')
            im = axs[1].imshow(A, aspect='auto', cmap='viridis', origin='upper',
                               extent=[t[0], t[-1], t[i1 - 1], t[i0]], vmax=np.percentile(A, 99.5))
            for a, _, _ in g['ref']:
                axs[1].axvline(a, color='w', lw=.3, alpha=.4)
            axs[1].set_xlabel('key frame time (s) — whole verse'); axs[1].set_ylabel('query frame time (s) — window')
            plt.colorbar(im, ax=axs[1], label='attention weight (layer 1, head mean)', pad=.01)
            axs[1].set_title('Time self-attention, layer 1: where each frame of the window looks (white lines = GT onsets)', fontsize=10, loc='left')
        else:                                                         # pitch attention first block
            B, Cc, T, P = h.shape
            x = h.permute(0, 2, 3, 1).reshape(B * T, P, Cc)[i0:i1]
            x = blk.enc.norm1(blk.inp(x) + blk.pe)
            _, A = blk.enc.self_attn(x, x, x, need_weights=True, average_attn_weights=True)
            A = A.mean(0).numpy()
            ps = [p for _, _, p in g['ref']]
            a, b = min(ps) - 21 - 14, max(ps) - 21 + 14
            fig, ax = plt.subplots(figsize=(8, 7))
            im = ax.imshow(A[a:b, a:b], origin='lower', cmap='viridis', extent=[a + 20.5, b + 20.5, a + 20.5, b + 20.5])
            plt.colorbar(im, ax=ax, label='attention weight (layer 1, head mean, window mean)')
            ax.set_xlabel('key pitch (MIDI)'); ax.set_ylabel('query pitch (MIDI)')
            ax.set_title(f'{name} · v{v} · pitch self-attention, frames {w0:.1f}–{w0 + 6:.1f} s', fontsize=10, loc='left')
        plt.tight_layout(); plt.savefig(os.path.join(d, f'attn_v{v}.png'), dpi=120); plt.close()


def loss_fig(name, real, d, plt):
    hs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(L.OUT, 'runs', real, 'seed*', 'history.json')))]
    keys = [k for k in hs[0]['history'][0]['train'] if k != 'total'] + ['total']
    fig, axs = plt.subplots(1, len(keys), figsize=(3.6 * len(keys), 3.4), squeeze=False)
    for ax, k in zip(axs[0], keys):
        for si, h in enumerate(hs):
            ep = [x['epoch'] for x in h['history']]
            ax.plot(ep, [x['train'][k] for x in h['history']], color='#3b6ea8', alpha=.8 if si == 0 else .35, lw=1.4 if si == 0 else 1)
            ax.plot(ep, [x['val'][k] for x in h['history']], color='#c97b2a', alpha=.8 if si == 0 else .35, lw=1.4 if si == 0 else 1)
            ax.axvline(h['best_epoch'], color='#999', lw=.8, ls=':')
        ax.set_title(k + ('  (weighted sum)' if k == 'total' else ''), fontsize=10)
        ax.set_xlabel('epoch')
    axs[0][0].plot([], [], color='#3b6ea8', label='train'); axs[0][0].plot([], [], color='#c97b2a', label='val')
    axs[0][0].legend(fontsize=8)
    fig.suptitle(f'{name}: loss terms per epoch (bold = seed 0, faint = seeds 1–2; dotted = early-stop epoch)', fontsize=10.5, x=.01, ha='left')
    plt.tight_layout(); plt.savefig(os.path.join(d, f'loss_{name}.png'), dpi=120); plt.close()


def table():
    out = {}
    for st in 'ABC':
        for n in STAGES[st]:
            s = stats(n)
            if s:
                out[n] = {k: v[:2] if isinstance(v, tuple) else v for k, v in s.items() if k != 'counts'}
                print(f"{n:10s} seeds={s['n']} all20 COn {s['all20_COn_F1'][0] * 100:5.1f}±{s['all20_COn_F1'][1] * 100:.1f} "
                      f"COnP {s['all20_COnP_F1'][0] * 100:5.1f}±{s['all20_COnP_F1'][1] * 100:.1f} | held COn {s['held_COn_F1'][0] * 100:5.1f} "
                      f"COnP {s['held_COnP_F1'][0] * 100:5.1f} | dev {s['dev_score'] * 100:5.1f} | ratio {s['all20_count_ratio'][0]:.2f} ep {s['best_epoch']}")
    L.dump(out, os.path.join(SUM, 'summary.json'))
    return out


if __name__ == '__main__':
    os.makedirs(SUM, exist_ok=True)
    cmd = sys.argv[1]
    if cmd == 'table':
        table()
    elif cmd == 'stage':
        stage_figs(sys.argv[2])
    elif cmd == 'forest':
        forest()
    elif cmd == 'global':
        global_figs(); data_audit()
    elif cmd == 'per':
        per_exp(sys.argv[2])
