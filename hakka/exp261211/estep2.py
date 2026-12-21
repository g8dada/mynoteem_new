"""Generalised E-step for the 261211 series: DTW cost variants (Exp 1), alpha variants (Exp 2),
SOLEA event-matching refinement + match-ratio reliability (Exp 4a/4b), pitch agreement (Exp 4c).

The baseline config (feat='Yn', domain='chroma', alpha=.25, gamma=0, no refinement) reproduces
hakka/estep_exp/common.align_verse(alpha=.25) exactly (checked in exp1_yn.py).
"""
import functools
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lib as L  # noqa: E402

C = L.C
CONTOUR_DIR = os.path.join(C.CACHE, 'bp_contour')
F0X_DIR = os.path.join(C.CACHE, 'f0x')          # crepe / pesto caches (pyin lives in cache/f0)
MAPS_DIR = os.path.join(L.EXP, 'cache', 'maps')  # trained-model posteriorgrams (Exp 1 N7)


# ---------------------------------------------------------------- features --
@functools.lru_cache(maxsize=256)
def load_contour(stem):
    return np.load(os.path.join(CONTOUR_DIR, f'{stem}.npz'))['contour']


def contour_to_semitones(ct):
    """(T,264) 3 bins/semitone, bin 3n = MIDI 21+n centre -> (T,88) max over bins 3n-1..3n+1."""
    T = len(ct)
    pad = np.concatenate([np.zeros((T, 1), ct.dtype), ct, np.zeros((T, 1), ct.dtype)], 1)
    return np.stack([pad[:, 3 * n:3 * n + 3].max(1) for n in range(88)], 1)


@functools.lru_cache(maxsize=512)
def f0_track(stem, src='pyin'):
    """(midi (T_src,), conf (T_src,), times (T_src,)) for an extractor; NaN midi = unvoiced."""
    if src == 'pyin':
        m, v = C.load_f0(stem)
        return m, v, np.arange(len(m)) * C.HOP / C.SR
    z = np.load(os.path.join(F0X_DIR, src, f'{stem}.npz'))
    return z['midi'], z['conf'], z['times']


def f0_on(stem, times, src='pyin'):
    if src == 'pyin':
        return C.f0_on_grid(stem, times)          # identical indexing to the v2 E-step
    m, v, t = f0_track(stem, src)
    idx = np.clip(np.round(np.interp(times, t, np.arange(len(t)))).astype(int), 0, len(t) - 1)
    return m[idx], v[idx]


def model_maps(stem, tag):
    """tag None = pretrained basic-pitch (cache/bp, exact frame times); else a cached trained-model map."""
    if tag is None:
        return C.load_bp(stem)
    z = np.load(os.path.join(MAPS_DIR, tag, f'{stem}.npz'))
    return z['note'], z['onset'], z['times']


def audio_pitch_feature(stem, feat, note, times):
    """(T,88) pitch salience used in place of Yn."""
    if feat == 'Yn':
        return note
    if feat == 'Yp':
        return contour_to_semitones(load_contour(stem))[:len(note)]
    if feat == 'YnYp':
        yp = contour_to_semitones(load_contour(stem))[:len(note)]
        return np.sqrt(np.clip(note * yp, 0, None))
    if feat == 'Yn_gate':
        m, v = f0_on(stem, times)
        keys = C.MIDI_LOW + np.arange(88)
        gate = np.where(np.isnan(m)[:, None], 0.0,
                        np.exp(-(keys[None, :] - np.nan_to_num(m)[:, None]) ** 2 / (2 * 1.0 ** 2)))
        gate = gate * v[:, None]
        return note * (0.1 + 0.9 * gate)          # keep 10 % floor so unvoiced/f0-miss frames are not empty
    if feat == 'Yn_sharp':
        from scipy.ndimage import median_filter
        return median_filter(note ** 2, size=(5, 1))
    raise KeyError(feat)


def _l2(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)


def to_chroma(pm):
    return C.chroma_from_pitchmap(pm)


def score_frames(notes, T):
    tick_max = max(t + d for t, d, _ in notes)
    return [(int(t / tick_max * (T - 1)), int((t + d) / tick_max * (T - 1))) for t, d, _ in notes], tick_max


def render_score(notes, T, domain, shift):
    fr, tick_max = score_frames(notes, T)
    if domain == 'chroma':
        S = np.zeros((T, 12), np.float32)
        for (f0, f1), (_, _, p) in zip(fr, notes):
            S[f0:max(f1, f0) + 1, p % 12] = 1.0
        return _l2(S), tick_max
    S = np.zeros((T, 88), np.float32)
    keys = C.MIDI_LOW + np.arange(88)
    for (f0, f1), (_, _, p) in zip(fr, notes):
        S[f0:max(f1, f0) + 1] = np.maximum(S[f0:max(f1, f0) + 1], np.exp(-(keys - (p + shift)) ** 2 / (2 * .5 ** 2)))
    return _l2(S), tick_max


def f0_feature(stem, times, domain):
    m, v = f0_on(stem, times)
    if domain == 'chroma':
        return C.chroma_from_f0(m, v)
    keys = C.MIDI_LOW + np.arange(88)
    F = np.where(np.isnan(m)[:, None], 0.0, np.exp(-(keys[None, :] - np.nan_to_num(m)[:, None]) ** 2 / (2 * .5 ** 2)))
    return _l2((F * v[:, None]).astype(np.float32))


DECAY = np.sqrt(np.linspace(1, 0, 11))[:-1]     # ~115 ms DLNCO-style decay


def _decay(x):
    from scipy.signal import lfilter
    return lfilter(DECAY, [1.0], x, axis=0)


def onset_cost(stem, onset, times, notes, T):
    """DLNCO-like onset cost: audio = Yo folded to chroma (max), normalised by its 99th pct, decayed;
    score = unit impulses at note-onset frames in the note's pitch class, decayed. Euclidean / sqrt(2)."""
    a = np.zeros((len(onset), 12), np.float32)
    for i in range(88):
        a[:, (C.MIDI_LOW + i) % 12] = np.maximum(a[:, (C.MIDI_LOW + i) % 12], onset[:, i])
    a = np.clip(a / (np.percentile(a.max(1), 99) + 1e-6), 0, 1)
    fr, _ = score_frames(notes, T)
    s = np.zeros((T, 12), np.float32)
    for (f0, _), (_, _, p) in zip(fr, notes):
        s[f0, p % 12] = 1.0
    a, s = _decay(a), _decay(s)
    from scipy.spatial.distance import cdist
    return (cdist(a, s) / np.sqrt(2)).astype(np.float32)


def cost_matrix(stem, cfg, maps=None):
    """cfg: feat, domain, alpha (float or 'per-frame' array via cfg['alpha_t']), gamma (onset term)."""
    note, onset, times = maps if maps is not None else model_maps(stem, cfg.get('maps'))
    T = len(note)
    notes, _ = C.load_score(stem)
    sh = C.octave_shift(stem)
    S, tick_max = render_score(notes, T, cfg['domain'], sh)
    A = audio_pitch_feature(stem, cfg['feat'], note, times)
    A = to_chroma(A) if cfg['domain'] == 'chroma' else _l2(A)
    Cn = 1.0 - A @ S.T
    alpha = cfg.get('alpha_t')
    if alpha is None:
        alpha = cfg['alpha']
    alpha = np.asarray(alpha, np.float32).reshape(-1, 1) if np.ndim(alpha) else float(alpha)
    Cm = (1 - alpha) * Cn
    if np.any(np.asarray(alpha) > 0):
        Cm = Cm + alpha * (1.0 - f0_feature(stem, times, cfg['domain']) @ S.T)
    if cfg.get('gamma', 0) > 0:
        Cm = Cm + cfg['gamma'] * onset_cost(stem, onset, times, notes, T)
    return Cm.astype(np.float32), tick_max, times


def align(stem, cfg, maps=None):
    """-> dict(notes=[(on,off,sung_pitch)], path, C, score_frames, times)"""
    Cm, tick_max, times = cost_matrix(stem, cfg, maps)
    wp = C.dtw_path(Cm)
    notes, _ = C.load_score(stem)
    m = C.path_to_notes(wp, notes, tick_max, len(Cm), times)
    sh = C.octave_shift(stem)
    out = [(on, off, p + sh) for (on, off, _), (_, _, p) in zip(m, notes)]
    return dict(notes=out, path=wp, C=Cm, score_frames=[x[2] for x in m], times=times)


# ------------------------------------------------------------ audio events --
def detect_events(stem, kind, maps=None):
    """Audio onset events [(t_sec, pitch or nan)].
    yo   : peaks of the basic-pitch onset posteriorgram restricted to ±1 semitone of the pyin f0
    f0   : voicing onsets + stable semitone changes of the (median-filtered) pyin f0
    flux : librosa spectral-flux onset detector on the (separated) vocal wav"""
    note, onset, times = maps if maps is not None else C.load_bp(stem)
    m, v = f0_on(stem, times)
    if kind == 'yo':
        keys = C.MIDI_LOW + np.arange(88)
        near = np.where(np.isnan(m)[:, None], 1.0, (np.abs(keys[None, :] - np.nan_to_num(m)[:, None]) <= 1.5))
        o = (onset * near).max(1)
        import librosa
        pk = librosa.util.peak_pick(o, pre_max=3, post_max=3, pre_avg=5, post_avg=5, delta=0.05, wait=4)
        pk = pk[o[pk] >= 0.2]
        ts = times[pk]
    elif kind == 'f0':
        from scipy.ndimage import median_filter
        mm = np.where(np.isnan(m), -1, m)
        mm = median_filter(mm, size=5)
        q = np.where(mm < 0, -1, np.round(mm))
        ev, prev, run = [], -1, 0
        for t in range(len(q)):
            if q[t] != prev:
                # accept a new pitch (or voicing start) once it persists >= 5 frames (~58 ms)
                if q[t] >= 0 and np.all(q[t:t + 5] == q[t]):
                    ev.append(t); prev = q[t]
                elif q[t] < 0 and np.all(q[t:t + 3] < 0):
                    prev = -1
        ts = times[np.array(ev, int)] if ev else np.zeros(0)
    elif kind == 'flux':
        import librosa
        y, sr = _wav(stem)
        ts = librosa.onset.onset_detect(y=y, sr=sr, hop_length=C.HOP, units='time', backtrack=False)
    else:
        raise KeyError(kind)
    out = []
    for t in ts:
        sel = (times >= t) & (times < t + 0.08)
        mv = m[sel][~np.isnan(m[sel])]
        out.append((float(t), float(np.round(np.median(mv))) if len(mv) else np.nan))
    return out


@functools.lru_cache(maxsize=64)
def _wav(stem):
    import librosa
    return librosa.load(C.wav_path(stem), sr=C.SR, mono=True)


def match_events(pred_on, pitches, events, eps, use_label, lam=0.01):
    """SOLEA matching (Pérez-Fernández et al., SMC 2025, Eq. 1): B(i,j)=1 iff |pred_i - t_j| <= eps
    (and the event pitch is within 1 semitone of the score pitch when use_label). Maximum one-to-one,
    order-preserving matching (DP), ties broken towards small |d|. Returns {score_idx: event_idx}."""
    n, k = len(pred_on), len(events)
    if k == 0:
        return {}
    et = np.array([e[0] for e in events]); ep = np.array([e[1] for e in events])
    d = np.abs(np.asarray(pred_on)[:, None] - et[None, :])
    B = d <= eps
    if use_label:
        pc = np.asarray(pitches, float)[:, None]
        B &= np.isnan(ep)[None, :] | (np.abs(ep[None, :] - pc) <= 1.0)
    W = np.where(B, 1.0 - lam * d / eps, -np.inf)
    D = np.zeros((n + 1, k + 1)); P = np.zeros((n + 1, k + 1), np.int8)
    for i in range(1, n + 1):
        for j in range(1, k + 1):
            best, bp = D[i - 1, j], 1
            if D[i, j - 1] > best:
                best, bp = D[i, j - 1], 2
            if np.isfinite(W[i - 1, j - 1]) and D[i - 1, j - 1] + W[i - 1, j - 1] > best:
                best, bp = D[i - 1, j - 1] + W[i - 1, j - 1], 3
            D[i, j], P[i, j] = best, bp
    out, i, j = {}, n, k
    while i > 0 and j > 0:
        if P[i, j] == 3:
            out[i - 1] = j - 1; i -= 1; j -= 1
        elif P[i, j] == 1:
            i -= 1
        else:
            j -= 1
    return out


def refine(notes, sframes, events, eps, use_label, iters):
    """Iterative SOLEA refinement. New onsets: matched notes take the event time; unmatched notes are placed
    by linear interpolation in score position between matched neighbours (outside: shifted like the nearest
    matched note). Returns (refined notes, matched mask)."""
    on = np.array([n[0] for n in notes]); pit = [n[2] for n in notes]
    x = np.asarray(sframes, float)
    matched = np.zeros(len(notes), bool)
    for _ in range(iters):
        mt = match_events(on, pit, events, eps, use_label)
        if not mt:
            break
        idx = np.array(sorted(mt)); tt = np.array([events[mt[i]][0] for i in idx])
        new = on.copy()
        new[idx] = tt
        um = np.setdiff1d(np.arange(len(on)), idx)
        if len(idx) >= 2 and len(um):
            inside = (x[um] >= x[idx[0]]) & (x[um] <= x[idx[-1]])
            new[um[inside]] = np.interp(x[um[inside]], x[idx], tt)
            lo = um[x[um] < x[idx[0]]]; hi = um[x[um] > x[idx[-1]]]
            new[lo] = on[lo] + (tt[0] - on[idx[0]]); new[hi] = on[hi] + (tt[-1] - on[idx[-1]])
        # keep order
        new = np.maximum.accumulate(new)
        on = new
        matched = np.zeros(len(notes), bool); matched[idx] = True
    out = []
    for k, (o0, off, p) in enumerate(notes):
        out.append((float(on[k]), float(max(off + (on[k] - o0), on[k] + 0.03)), p))
    return out, matched


def match_reliability(notes, matched, win=2.0):
    """Per-note reliability = fraction of matched notes among notes whose onset lies within ±win s."""
    on = np.array([n[0] for n in notes])
    return np.array([matched[np.abs(on - t) <= win].mean() for t in on])


def chunk_keep(notes, matched, min_len=2.5):
    """Paper rule: keep only runs of consecutive matched notes spanning >= min_len s."""
    keep = np.zeros(len(notes), bool)
    i = 0
    while i < len(notes):
        if not matched[i]:
            i += 1; continue
        j = i
        while j + 1 < len(notes) and matched[j + 1]:
            j += 1
        if notes[j][1] - notes[i][0] >= min_len:
            keep[i:j + 1] = True
        i = j + 1
    return keep


# ----------------------------------------------------------- pitch agreement --
F0_SRCS = ('pyin', 'crepe', 'pesto')


def note_f0_modes(stem, notes, srcs=F0_SRCS, conf_thr=0.5, min_frames=3):
    """Per note and extractor: mode of the semitone-quantised f0 inside [on, off] (voiced frames only)."""
    out = []
    tracks = {s: f0_track(stem, s) for s in srcs}
    for on, off, _ in notes:
        row = {}
        for s, (m, v, t) in tracks.items():
            sel = (t >= on) & (t < off) & (v >= conf_thr) & ~np.isnan(m)
            q = np.round(m[sel]).astype(int)
            if len(q) >= min_frames:
                vals, cnt = np.unique(q, return_counts=True)
                row[s] = int(vals[np.argmax(cnt)])
            else:
                row[s] = None
        out.append(row)
    return out


def agreement_category(score_pitch, modes):
    """Paper §4.1 categories (needs all extractors voiced; else 'unvoiced')."""
    v = [modes[s] for s in F0_SRCS]
    if any(x is None for x in v):
        return 'f0 unvoiced'
    if all(x == score_pitch for x in v):
        return 'total agreement'
    if len(set(v)) == 1:
        return 'consistent mismatch'
    if len(set(v)) == 3 and score_pitch not in v:
        return 'total disagreement'
    return 'other'
