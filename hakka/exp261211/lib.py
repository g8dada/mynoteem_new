"""Shared code for the 261211 experiment series (see runs/261211_exp/PLAN.md).

* paths / splits      : certified GT, 12 held-out training verses for the pseudo-label validation loss
* metrics             : COn / COnP precision-recall-F1 (mir_eval, ±50 ms, no offsets) on the full
                        934-note reference, plus recall on the 596 TAPPED notes only (the interpolated
                        melisma onsets are not real ground truth)
* statistics          : paired bootstrap over verses (seed-averaged)
* plotting            : one consistent colour/marker language for every PNG of the series
"""
import json
import os
import sys

ROOT = '/data/hakka/mynoteem_new'
EXP = os.path.join(ROOT, 'runs', '261211_exp')
os.environ.setdefault('ESTEP_OUT', EXP)          # common.OUT -> no stale GT-offset json is picked up
sys.path.insert(0, os.path.join(ROOT, 'hakka', 'estep_exp'))
sys.path.insert(0, ROOT)
sys.path.insert(0, '/data/hakka/basic-pitch')
sys.path.insert(0, os.path.join(ROOT, 'basic_pitch'))

import numpy as np  # noqa: E402
import common as C  # noqa: E402

assert C.gt_offsets() == {}, 'certified GT must be used as-is (no automatic offsets)'

GT, DEV, HELD = C.GT_STEMS, C.DEV_STEMS, C.HELD_STEMS
SUBSETS = {'held-out v6-20': HELD, 'all 20 verses': GT, 'dev v1-5': DEV}
FPS = C.SR / C.HOP
N_FRAMES, N_KEYS = 172, 88
ONSET_T, FRAME_T = 0.5, 0.3
TOL = 0.05


# ------------------------------------------------------------------ splits --
def song_of(stem):
    return stem.rsplit('_verse_', 1)[0]


def split_train_val():
    """12 held-out verses: evenly spaced within each training song (2 per song; song 9 has only 4 verses
    -> 1, and the largest song gives 3). Fixed for every run of the series."""
    tr = C.train_stems()
    by = {}
    for s in tr:
        by.setdefault(song_of(s), []).append(s)
    n_take = {k: 2 for k in by}
    small = min(by, key=lambda k: len(by[k])); big = max(by, key=lambda k: len(by[k]))
    n_take[small] -= 1; n_take[big] += 1
    val = []
    for k, ss in sorted(by.items()):
        ss = sorted(ss)
        idx = np.linspace(0, len(ss) - 1, n_take[k] + 2)[1:-1].round().astype(int)
        val += [ss[i] for i in idx]
    val = sorted(val)
    return [s for s in tr if s not in val], val


TRAIN, VAL = split_train_val()


# ----------------------------------------------------------------- metrics --
def _arr(notes):
    import mir_eval
    if not notes:
        return np.zeros((0, 2)), np.zeros(0)
    iv = np.array([[a, max(b, a + 1e-3)] for a, b, _ in notes])
    return iv, mir_eval.util.midi_to_hz(np.array([p for _, _, p in notes], float))


def match_verse(stem, est):
    """mir_eval matching of one verse. Returns counts + the per-note classification used by the piano rolls."""
    import mir_eval
    g = C.load_gt(stem)
    ri, rp = _arr(g['ref'])
    ei, ep = _arr(est)
    mp = mir_eval.transcription.match_notes(ri, rp, ei, ep, onset_tolerance=TOL, offset_ratio=None)
    mo = mir_eval.transcription.match_note_onsets(ri, ei, onset_tolerance=TOL)
    tapped = set(g['anchor_idx'])
    return dict(tp_on=len(mo), tp_onp=len(mp), nref=len(ri), nest=len(ei),
                tap_on=sum(r in tapped for r, _ in mo), tap_onp=sum(r in tapped for r, _ in mp), n_tap=len(tapped),
                est_onp=sorted(e for _, e in mp), est_on=sorted(e for _, e in mo),
                ref_on=sorted(r for r, _ in mo))


def score(est_by_stem, keep_detail=False):
    out = {}
    for s, est in est_by_stem.items():
        m = match_verse(s, est)
        if not keep_detail:
            m = {k: v for k, v in m.items() if not isinstance(v, list)}
        out[s] = m
    return out


def pool(counts, stems):
    t = {k: sum(counts[s][k] for s in stems)
         for k in ('tp_on', 'tp_onp', 'nref', 'nest', 'tap_on', 'tap_onp', 'n_tap')}
    P = lambda tp: tp / max(1, t['nest'])                  # noqa: E731
    R = lambda tp: tp / max(1, t['nref'])                  # noqa: E731
    F = lambda tp: 2 * tp / max(1, t['nref'] + t['nest'])  # noqa: E731
    return {'COn_P': P(t['tp_on']), 'COn_R': R(t['tp_on']), 'COn_F1': F(t['tp_on']),
            'COnP_P': P(t['tp_onp']), 'COnP_R': R(t['tp_onp']), 'COnP_F1': F(t['tp_onp']),
            'tap_COn_R': t['tap_on'] / max(1, t['n_tap']), 'tap_COnP_R': t['tap_onp'] / max(1, t['n_tap']),
            'n_est': t['nest'], 'n_ref': t['nref'], 'n_tap': t['n_tap']}


METRIC_KEYS = ['COn_P', 'COn_R', 'COn_F1', 'COnP_P', 'COnP_R', 'COnP_F1', 'tap_COn_R', 'tap_COnP_R']
METRIC_LABEL = {'COn_P': 'COn precision', 'COn_R': 'COn recall', 'COn_F1': 'COn F1',
                'COnP_P': 'COnP precision', 'COnP_R': 'COnP recall', 'COnP_F1': 'COnP F1',
                'tap_COn_R': 'COn recall (tapped only)', 'tap_COnP_R': 'COnP recall (tapped only)'}


def onset_errors_labels(stem, notes):
    """Signed onset error of E-step labels on the tapped notes (labels are 1:1 with score notes)."""
    return C.onset_errors(stem, [n[0] for n in notes])


def label_metrics(lab, stems):
    """Label quality = labels scored as a transcription (same P/R/F1 as a model) + within-50/100 ms."""
    m = pool(score({s: [tuple(n) for n in lab[s]['notes']] for s in stems}), stems)
    e = np.abs(np.concatenate([onset_errors_labels(s, lab[s]['notes']) for s in stems]))
    m.update(within_50=float((e <= .05).mean()), within_100=float((e <= .1).mean()),
             median_abs_ms=float(np.median(e) * 1000))
    return m


# -------------------------------------------------------------- statistics --
RNG = np.random.default_rng(0)


def boot_diff(counts_a, counts_b, stems, metric='COn_F1', n=4000):
    """counts_x: list over seeds of per-verse count dicts. Paired bootstrap over verses of the
    seed-averaged pooled metric. Returns dict(diff, lo, hi, wins, n)."""
    def val(cs, ss):
        return float(np.mean([pool(c, ss)[metric] for c in cs]))
    d0 = val(counts_a, stems) - val(counts_b, stems)
    st = np.array(stems)
    ds = [val(counts_a, list(st[ix])) - val(counts_b, list(st[ix]))
          for ix in RNG.integers(0, len(st), (n, len(st)))]
    wins = sum(val(counts_a, [s]) > val(counts_b, [s]) for s in stems)
    ties = sum(abs(val(counts_a, [s]) - val(counts_b, [s])) < 1e-12 for s in stems)
    return dict(diff=d0, lo=float(np.percentile(ds, 2.5)), hi=float(np.percentile(ds, 97.5)),
                wins=int(wins), ties=int(ties), n=len(stems))


def fmt_ci(b, pct=True):
    k = 100 if pct else 1
    sig = '' if b['lo'] <= 0 <= b['hi'] else ' *'
    return f"{b['diff'] * k:+.1f} [{b['lo'] * k:+.1f}, {b['hi'] * k:+.1f}]{sig} ({b['wins']}/{b['n']})"


# ------------------------------------------------------------- model maps --
def stitch(model, hcqt_np, dev):
    """Full-verse note/onset posteriorgram from 2 s / 1 s-hop HCQT windows (same as stage_c.stitch)."""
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


ONSET_GRID = (0.3, 0.4, 0.5, 0.6, 0.7)
FRAME_GRID = (0.2, 0.3, 0.4)


def eval_maps(maps, tuned=False):
    """maps {stem: (note, onset, times)} -> counts at the fixed thresholds; with tuned=True also the
    counts at the (onset, frame) thresholds that maximise COn F1 on dev v1-5 ONLY."""
    fixed = score({s: decode(n, o) for s, (n, o, _) in maps.items()})
    if not tuned:
        return fixed, None
    best, best_f = None, -1
    cache = {}
    for ot in ONSET_GRID:
        for ft in FRAME_GRID:
            c = score({s: decode(*maps[s][:2], onset_t=ot, frame_t=ft) for s in DEV})
            f = pool(c, DEV)['COn_F1']
            if f > best_f:
                best_f, best = f, (ot, ft)
            cache[(ot, ft)] = c
    tuned_c = score({s: decode(*maps[s][:2], onset_t=best[0], frame_t=best[1]) for s in maps})
    return fixed, {'thr': best, 'counts': tuned_c}


def load_test_hcqt():
    return {s: np.load(os.path.join(C.HCQT_DIR, f'{s}.npz'))['hcqt'] for s in GT}


# ---------------------------------------------------------------- plotting --
def plt_setup():
    import matplotlib
    matplotlib.use('Agg')
    from viz_common import setup_cjk_font
    setup_cjk_font()
    import matplotlib.pyplot as plt
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                         'grid.alpha': .25, 'font.size': 10})
    return plt


# fixed colours: reference systems are always the same colour in every figure
FIXED_COL = {'P': '#7f7f7f', 'B0': '#1f77b4'}
# no red / green / orange: those are reserved for the ▼ markers in the piano rolls
PALETTE = ['#9467bd', '#8c564b', '#17becf', '#e377c2', '#393b79', '#bcbd22', '#637939', '#7b4173', '#3182bd', '#843c39']


def colors_for(names):
    out, k = {}, 0
    for n in names:
        if n in FIXED_COL:
            out[n] = FIXED_COL[n]
        else:
            out[n] = PALETTE[k % len(PALETTE)]; k += 1
    return out


def pianoroll_panel(ax, stem, notes, color, title, show_lyrics=False, y_range=None, bg=None):
    """One system vs the GT on one axis.
    GT      : light-yellow filled bars (dark edge = tapped onset, no edge = interpolated melisma onset)
    system  : coloured outline bars
    marker  : ▼ above each system note — green = onset+pitch correct (COnP), orange = onset only (COn, wrong pitch),
              red = false positive (no GT onset within 50 ms);  grey × below a GT note = missed (no COn match)"""
    from matplotlib.patches import Rectangle
    g = C.load_gt(stem)
    m = match_verse(stem, notes)
    if bg is not None:
        nm, times = bg
        ax.imshow(nm.T, origin='lower', aspect='auto', cmap='Greys', vmin=0, vmax=1.6, alpha=.5,
                  extent=[times[0], times[-1], C.MIDI_LOW - .5, C.MIDI_LOW + 87.5], zorder=0)
    tapped = set(g['anchor_idx'])
    for i, (a, b, p) in enumerate(g['ref']):
        ax.add_patch(Rectangle((a, p - .45), b - a, .9, fc='#ffe08a', ec='#8a6d00' if i in tapped else 'none',
                               lw=.8, zorder=1))
    hit_ref = set(m['ref_on'])
    for i, (a, b, p) in enumerate(g['ref']):
        if i not in hit_ref:
            ax.plot(a + .02, p - .95, 'x', color='#555555', ms=5, mew=1.3, zorder=4)
    onp, on = set(m['est_onp']), set(m['est_on'])
    for j, (a, b, p) in enumerate(notes):
        ax.add_patch(Rectangle((a, p - .3), max(b - a, .02), .6, fill=False, ec=color, lw=1.6, zorder=2))
        c = '#2ca02c' if j in onp else ('#ff7f0e' if j in on else '#d62728')
        ax.plot(a, p + .85, 'v', color=c, ms=5, zorder=3)
    c = pool({stem: {k: v for k, v in m.items() if not isinstance(v, list)}}, [stem])
    ax.set_title(f"{title}   COn F1 {c['COn_F1']:.2f} (P {c['COn_P']:.2f} / R {c['COn_R']:.2f})   "
                 f"COnP F1 {c['COnP_F1']:.2f}   #notes {c['n_est']} vs GT {c['n_ref']}",
                 loc='left', fontsize=10, color=color if color != '#ffe08a' else 'k')
    ps = [p for _, _, p in g['ref']]
    ax.set_ylim(*(y_range or (min(ps) - 5, max(ps) + 5)))
    ax.set_ylabel('MIDI (sung)')
    if show_lyrics:
        notes_s, lyr = C.load_score(stem)
        for i, t in zip(g['anchor_idx'], g['anchor_t']):
            ax.text(t, (y_range or (0, max(ps) + 5))[1] - 1.2, lyr[i], fontsize=8, ha='center', va='top')
    return c


PIANO_VERSES = (6, 9, 14, 19)


def pianoroll_figure(path, stem, systems, suptitle, bg=None):
    """systems: list of (name, notes, colour). One row per system, shared x and y."""
    plt = plt_setup()
    g = C.load_gt(stem)
    ps = [p for _, _, p in g['ref']]
    yr = (min(ps) - 5, max(ps) + 6)
    fig, axs = plt.subplots(len(systems), 1, figsize=(17, 2.55 * len(systems) + .9), sharex=True, squeeze=False)
    for k, (ax, (name, notes, col)) in enumerate(zip(axs[:, 0], systems)):
        pianoroll_panel(ax, stem, notes, col, name, show_lyrics=(k == 0), y_range=yr, bg=bg)
        ax.grid(alpha=.15)
    axs[-1, 0].set_xlim(0, max(b for _, b, _ in g['ref']) + .8); axs[-1, 0].set_xlabel('time (s)')
    fig.suptitle(suptitle + '\nyellow = GT (dark edge = tapped onset)   outline = system   '
                 '▼ green = onset+pitch ok, orange = onset ok / wrong pitch, red = false onset   × = missed GT note',
                 fontsize=10.5)
    plt.tight_layout()
    plt.savefig(path, dpi=110); plt.close()


def dump(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(obj, open(path, 'w'), indent=1, ensure_ascii=False, default=float)
