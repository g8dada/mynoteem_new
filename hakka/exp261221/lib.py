"""261221 attention-refiner series — shared code (see runs/261221_attention/DESIGN.md).

data    : hakka/data_261221 (manifest.csv, audio/, xml_octave/, gt/)
cache   : hakka/data_261221/bp/<song>/verse_<tag>#<shift>.npz   (frozen basic-pitch note/onset, run_inference)
model   : Refiner — conv stem -> {none | time | pitch | axial} attention -> zero-init conv out (residual in logit space)
losses  : soft-DTW divergence, frame pitch histogram, note count, score-informed note-value DP, monophony, anchor
metrics : COn / COnP (mir_eval, ±50 ms) on song 1 v1-20, the same code as the 261211 series
"""
import functools
import json
import math
import os
import sys

import numpy as np
import pandas as pd

ROOT = '/data/hakka/mynoteem_new'
DATA = os.path.join(ROOT, 'hakka', 'data_261221')
BP = os.path.join(DATA, 'bp')
OUT = os.path.join(ROOT, 'runs', '261221_attention')
os.environ['ESTEP_OUT'] = OUT                     # common.gt_offsets() must find no offset json
sys.path.insert(0, os.path.join(ROOT, 'hakka', 'estep_exp'))
sys.path.insert(0, os.path.join(ROOT, 'hakka', 'exp261211'))
sys.path.insert(0, ROOT)
sys.path.insert(0, '/data/hakka/basic-pitch')

import common as C  # noqa: E402

SHIFTS = list(range(-5, 6))
TEST_SONG = '1_33-2HL-212B勸賭歌'
SR, HOP = 22050, 256
FPS = SR / HOP


@functools.lru_cache(None)
def manifest():
    return pd.read_csv(os.path.join(DATA, 'manifest.csv'), dtype={'verse': str})


def stem(song, verse):
    return f'{song}_verse_{verse}'


def split_stems(split):
    m = manifest()
    return [stem(r.song, r.verse) for r in m[m.split == split].itertuples()]


def parse_stem(s):
    song, v = s.rsplit('_verse_', 1)
    return song, v


def wav_path(s):
    song, v = parse_stem(s)
    return os.path.join(DATA, 'audio', song, f'verse_{v}.wav')


def xml_path(s, octave=True):
    return os.path.join(DATA, 'xml_octave' if octave else 'xml_original', f'{s}.xml')


def bp_path(s, shift=0):
    song, v = parse_stem(s)
    return os.path.join(BP, song, f'verse_{v}#{shift:+d}.npz')


@functools.lru_cache(None)
def octave_of(s):
    m = manifest()
    song, v = parse_stem(s)
    return int(m[(m.song == song) & (m.verse == v)].octave_shift.iloc[0])


# --------------------------------------------------- GT (re-uses 261208/261211 code) --
C.XML_DIR = os.path.join(DATA, 'xml_original')
C.MAN_DIR = os.path.join(DATA, 'gt', TEST_SONG)
C.octave_shift = octave_of                         # sung-octave shift from the dataset's octave_log
GT = [stem(TEST_SONG, f'{v:02d}') for v in range(1, 21)]
HELD = GT[5:]
assert C.gt_offsets() == {}, 'certified GT must be used as-is'


@functools.lru_cache(maxsize=None)
def score_notes(s, shift=0):
    """Octave-adjusted score notes (+shift) with rests trimmed:
    returns array (K,3) [onset_beats, dur_beats, midi]; beats = quarter notes, time origin = first note."""
    from frame_dtw_align import parse_score_xml
    notes, _ = parse_score_xml(xml_path(s, octave=True))
    a = np.array(notes, float)
    a[:, 0] -= a[:, 0].min()
    a[:, :2] /= 480.0
    a[:, 2] += shift
    return a


# ------------------------------------------------------------------ decoding/metrics --
def frame_times(n):
    return C.bp_frame_times(n)


def decode(note, onset, onset_t=0.5, frame_t=0.3):
    from basic_pitch.note_creation import output_to_notes_polyphonic
    t = frame_times(len(note))
    ev = output_to_notes_polyphonic(note, onset, onset_thresh=onset_t, frame_thresh=frame_t,
                                    min_note_len=11, infer_onsets=True, max_freq=None, min_freq=None,
                                    melodia_trick=True)
    return [(float(t[min(s, len(t) - 1)]), float(t[min(e, len(t) - 1)]), int(p)) for s, e, p, _ in ev]


def _arr(notes):
    import mir_eval
    if not notes:
        return np.zeros((0, 2)), np.zeros(0)
    iv = np.array([[a, max(b, a + 1e-3)] for a, b, _ in notes])
    return iv, mir_eval.util.midi_to_hz(np.array([p for _, _, p in notes], float))


def match_verse(s, est):
    import mir_eval
    g = C.load_gt(s)
    ri, rp = _arr(g['ref'])
    ei, ep = _arr(est)
    mp = mir_eval.transcription.match_notes(ri, rp, ei, ep, onset_tolerance=0.05, offset_ratio=None)
    mo = mir_eval.transcription.match_note_onsets(ri, ei, onset_tolerance=0.05)
    return dict(tp_on=len(mo), tp_onp=len(mp), nref=len(ri), nest=len(ei),
                est_onp=sorted(e for _, e in mp), est_on=sorted(e for _, e in mo), ref_on=sorted(r for r, _ in mo))


def counts(est_by_stem):
    return {s: {k: v for k, v in match_verse(s, e).items() if not isinstance(v, list)} for s, e in est_by_stem.items()}


def pool(cnt, stems):
    t = {k: sum(cnt[s][k] for s in stems) for k in ('tp_on', 'tp_onp', 'nref', 'nest')}
    f = lambda tp: 2 * tp / max(1, t['nref'] + t['nest'])  # noqa: E731
    return {'COn_F1': f(t['tp_on']), 'COnP_F1': f(t['tp_onp']),
            'COn_P': t['tp_on'] / max(1, t['nest']), 'COn_R': t['tp_on'] / max(1, t['nref']),
            'COnP_P': t['tp_onp'] / max(1, t['nest']), 'COnP_R': t['tp_onp'] / max(1, t['nref']),
            'n_est': t['nest'], 'n_ref': t['nref'], 'count_ratio': t['nest'] / max(1, t['nref'])}


RNG = np.random.default_rng(0)


def boot_diff(ca, cb, stems, metric='COn_F1', n=4000):
    """ca/cb: list over seeds of per-verse count dicts. Paired bootstrap over verses."""
    def val(cs, ss):
        return float(np.mean([pool(c, ss)[metric] for c in cs]))
    d0 = val(ca, stems) - val(cb, stems)
    st = np.array(stems)
    ds = [val(ca, list(st[ix])) - val(cb, list(st[ix])) for ix in RNG.integers(0, len(st), (n, len(st)))]
    return dict(diff=d0, lo=float(np.percentile(ds, 2.5)), hi=float(np.percentile(ds, 97.5)))


# ----------------------------------------------------------------------------- model --
def build_model(arch, mode, n_layers=2, ch=16, d_time=128, d_pitch=32, heads=4):
    import torch
    import torch.nn as nn

    class TimeAttn(nn.Module):
        """tokens = frames; feature = (ch x 88) projected to d_time."""
        def __init__(self):
            super().__init__()
            self.inp = nn.Linear(ch * 88, d_time)
            self.enc = nn.TransformerEncoderLayer(d_time, heads, 2 * d_time, dropout=0.1, batch_first=True, norm_first=True)
            self.out = nn.Linear(d_time, ch * 88)

        def forward(self, h):                       # h (B, ch, T, 88)
            B, Cc, T, P = h.shape
            x = h.permute(0, 2, 1, 3).reshape(B, T, Cc * P)
            z = self.inp(x)
            pos = torch.arange(T, device=h.device, dtype=torch.float32)[:, None]
            div = torch.exp(torch.arange(0, d_time, 2, device=h.device).float() * (-math.log(10000.0) / d_time))
            pe = torch.zeros(T, d_time, device=h.device)
            pe[:, 0::2] = torch.sin(pos * div); pe[:, 1::2] = torch.cos(pos * div)
            z = self.enc(z + pe)
            return h + self.out(z).reshape(B, T, Cc, P).permute(0, 2, 1, 3)

    class PitchAttn(nn.Module):
        """tokens = 88 pitches within one frame; feature = ch projected to d_pitch, + learned pitch embedding."""
        def __init__(self):
            super().__init__()
            self.inp = nn.Linear(ch, d_pitch)
            self.pe = nn.Parameter(torch.zeros(88, d_pitch))
            nn.init.normal_(self.pe, std=0.02)
            self.enc = nn.TransformerEncoderLayer(d_pitch, heads, 2 * d_pitch, dropout=0.1, batch_first=True, norm_first=True)
            self.out = nn.Linear(d_pitch, ch)

        def forward(self, h):
            B, Cc, T, P = h.shape
            x = h.permute(0, 2, 3, 1).reshape(B * T, P, Cc)
            z = self.enc(self.inp(x) + self.pe)
            return h + self.out(z).reshape(B, T, P, Cc).permute(0, 3, 1, 2)

    class Refiner(nn.Module):
        def __init__(self):
            super().__init__()
            self.arch, self.mode = arch, mode
            self.stem = nn.Sequential(nn.Conv2d(2, ch, 3, padding=1), nn.GELU(), nn.Conv2d(ch, ch, 3, padding=1), nn.GELU())
            blocks = []
            for _ in range(n_layers if arch in ('time', 'pitch', 'axial') else 0):
                if arch in ('time', 'axial'):
                    blocks.append(TimeAttn())
                if arch in ('pitch', 'axial'):
                    blocks.append(PitchAttn())
            self.blocks = nn.ModuleList(blocks)
            self.head = nn.Conv2d(ch, 2 if mode == 'NO' else 1, 3, padding=1)
            nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)

        def forward(self, yn, yo):                  # (B, T, 88) each, probabilities
            eps = 1e-4
            ln = torch.logit(yn.clamp(eps, 1 - eps)); lo = torch.logit(yo.clamp(eps, 1 - eps))
            h = self.stem(torch.stack([yn, yo], 1))
            for b in self.blocks:
                h = b(h)
            d = self.head(h)
            yn2 = torch.sigmoid(ln + d[:, 0])
            yo2 = torch.sigmoid(lo + d[:, 1]) if self.mode == 'NO' else yo
            return yn2, yo2

    return Refiner()


# ---------------------------------------------------------------------------- losses --
def _sdtw_numba():
    from numba import njit

    @njit(cache=True)
    def fwd(D, gamma):
        N, M = D.shape
        R = np.full((N + 2, M + 2), np.inf)
        R[0, 0] = 0.0
        for i in range(1, N + 1):
            for j in range(1, M + 1):
                r0 = -R[i - 1, j - 1] / gamma; r1 = -R[i - 1, j] / gamma; r2 = -R[i, j - 1] / gamma
                rmax = max(max(r0, r1), r2)
                s = np.exp(r0 - rmax) + np.exp(r1 - rmax) + np.exp(r2 - rmax)
                R[i, j] = D[i - 1, j - 1] - gamma * (np.log(s) + rmax)
        return R

    @njit(cache=True)
    def bwd(D_, R, gamma):
        N, M = D_.shape
        D = np.zeros((N + 2, M + 2)); E = np.zeros((N + 2, M + 2))
        D[1:N + 1, 1:M + 1] = D_
        E[N + 1, M + 1] = 1.0
        R[:, M + 1] = -np.inf; R[N + 1, :] = -np.inf; R[N + 1, M + 1] = R[N, M]
        for j in range(M, 0, -1):
            for i in range(N, 0, -1):
                a = np.exp((R[i + 1, j] - R[i, j] - D[i + 1, j]) / gamma)
                b = np.exp((R[i, j + 1] - R[i, j] - D[i, j + 1]) / gamma)
                c = np.exp((R[i + 1, j + 1] - R[i, j] - D[i + 1, j + 1]) / gamma)
                E[i, j] = E[i + 1, j] * a + E[i, j + 1] * b + E[i + 1, j + 1] * c
        return E[1:N + 1, 1:M + 1]
    return fwd, bwd


_SD = None


def soft_dtw(D, gamma=0.1):
    """Differentiable soft-DTW value of a cost matrix D (torch, any device). Numba on CPU (Cuturi & Blondel 2017)."""
    import torch
    global _SD
    if _SD is None:
        _SD = _sdtw_numba()
    fwd, bwd = _SD

    class F(torch.autograd.Function):
        @staticmethod
        def forward(ctx, d):
            dn = d.detach().double().cpu().numpy()
            R = fwd(dn, gamma)
            ctx.save_for_backward(d)
            ctx.R, ctx.dn = R, dn
            return d.new_tensor(R[-2, -2])

        @staticmethod
        def backward(ctx, g):
            (d,) = ctx.saved_tensors
            E = bwd(ctx.dn, ctx.R.copy(), gamma)
            return g * d.new_tensor(E)
    return F.apply(D)


def cos_cost(a, b, eps=1e-3):
    a = a / (a.norm(dim=1, keepdim=True) + eps)
    b = b / (b.norm(dim=1, keepdim=True) + eps)
    return 1 - a @ b.T


def pool_time(x, k):
    import torch.nn.functional as F
    return F.avg_pool1d(x.T[None], k, k, ceil_mode=True)[0].T


def score_roll(notes, n_frames):
    """(K,3) beats -> (n_frames, 88) binary roll, the trimmed score stretched over n_frames."""
    import torch
    S = torch.zeros(n_frames, 88)
    end = float((notes[:, 0] + notes[:, 1]).max())
    for on, du, p in notes:
        k = int(p) - 21
        if 0 <= k < 88:
            a = int(on / end * (n_frames - 1)); b = int((on + du) / end * (n_frames - 1))
            S[a:max(b, a + 1), k] = 1
    return S


def onset_roll(notes, n_frames):
    """(K,3) beats -> (n_frames, 88): 1 at the onset frame of each score note (same stretch as score_roll)."""
    import torch
    S = torch.zeros(n_frames, 88)
    end = float((notes[:, 0] + notes[:, 1]).max())
    for on, du, p in notes:
        k = int(p) - 21
        if 0 <= k < 88:
            S[int(on / end * (n_frames - 1)), k] = 1
    return S


def loss_dtw(yn2, notes, yo2=None, gamma=0.1, pool_k=4):
    """Soft-DTW divergence between pool(Yn') and the score roll, cost 1-cosine, normalised by 2N.
    Mode NO (yo2 given): features are [Yn' (avg-pooled), Yo' (max-pooled)] vs [note roll, onset roll],
    so the onset head is also trained towards the score onsets."""
    import torch
    import torch.nn.functional as F
    x = pool_time(yn2, pool_k)
    S = score_roll(notes, len(x)).to(x.device)
    if yo2 is not None:
        xo = F.max_pool1d(yo2.T[None], pool_k, pool_k, ceil_mode=True)[0].T
        x = torch.cat([x, xo], 1)
        S = torch.cat([S, onset_roll(notes, len(S)).to(x.device)], 1)
    dxy = soft_dtw(cos_cost(x, S), gamma)
    dxx = soft_dtw(cos_cost(x, x), gamma)
    dyy = soft_dtw(cos_cost(S, S), gamma).detach()
    return (dxy - 0.5 * (dxx + dyy)) / (2 * len(x))


def loss_hist(yn2, notes):
    import torch
    h = yn2.sum(0); h = h / (h.sum() + 1e-6)
    t = torch.zeros(88, device=yn2.device)
    for _, du, p in notes:
        if 0 <= int(p) - 21 < 88:
            t[int(p) - 21] += float(du)
    t = t / t.sum()
    return (h - t).abs().sum()


def onset_strength(yn2, yo2, mode):
    import torch
    if mode == 'NO':
        return yo2
    d = torch.relu(yn2[1:] - yn2[:-1])
    return torch.cat([d[:1] * 0, d], 0)


def loss_count(O, notes, kappa):
    import torch
    c = O.sum(0) / kappa
    t = torch.zeros(88, device=O.device)
    for _, _, p in notes:
        if 0 <= int(p) - 21 < 88:
            t[int(p) - 21] += 1
    return (c - t).abs().sum() / len(notes)


def loss_nv(O, notes, dur_s, fps=FPS, pool_k=2, alpha=1.0, gamma=0.1, tau_grid=(0.8, 0.9, 1.0, 1.12, 1.25)):
    """Score-informed, differentiable Ellis-07 DP.
    Each score note k (pitch p_k, value d_k beats) must take an onset time t_k:
      D_k(t) = O(t, p_k) + softmax_g over Δ in [d_{k-1}τ/4, 4 d_{k-1}τ] of  D_{k-1}(t-Δ) - α (log(Δ / (d_{k-1} τ)))²
    score = softmax_g over t of D_K(t); τ (s/beat) marginalised with softmax_g over a grid around duration/beats.
    Returns -score / K."""
    import torch
    import torch.nn.functional as F
    O = F.avg_pool1d(O.T[None], pool_k, pool_k, ceil_mode=True)[0].T * pool_k   # keep peak mass
    T = O.shape[0]
    fr = fps / pool_k
    K = len(notes)
    # fixed onset budget (Ellis normalises the onset envelope): without it the DP reward is maximised by
    # raising onset strength everywhere (seen in the first B5 run: 6.7x too many notes)
    O = O * (K / (O.sum() + 1e-6))
    span = float((notes[:, 0] + notes[:, 1]).max())
    tau0 = 0.9 * dur_s / span
    pk = np.clip(notes[:, 2].astype(int) - 21, 0, 87)
    sm = lambda x, dim: gamma * torch.logsumexp(x / gamma, dim)  # noqa: E731
    per_tau = []
    for g in tau_grid:
        tau = tau0 * g
        Dp = O[:, pk[0]].clone()                   # D_1(t)
        for k in range(1, K):
            d = max(float(notes[k - 1, 1]), 0.125) * tau * fr   # expected gap (frames)
            lo, hi = max(1, int(d / 4)), max(2, min(int(math.ceil(4 * d)), T - 1))
            deltas = torch.arange(lo, hi + 1, device=O.device, dtype=torch.float32)
            pen = alpha * torch.log(deltas / d) ** 2                     # (W,)
            Dpad = torch.cat([torch.full((hi,), -1e4, device=O.device), Dp])  # D_{k-1}(t-Δ), -inf before start
            idx = torch.arange(T, device=O.device)[:, None] + hi - deltas.long()[None, :]
            cand = Dpad[idx] - pen[None, :]                              # (T, W)
            Dp = O[:, pk[k]] + sm(cand, 1)
        per_tau.append(sm(Dp, 0))
    sc = sm(torch.stack(per_tau), 0)
    return -sc / K


def loss_mono(yn2):
    import torch
    return torch.relu(yn2.sum(1) - 1).mean()


def loss_anchor(yn2, yn, yo2=None, yo=None):
    """Bernoulli KL(Y || Y') per frame (sum over pitch, mean over time): 0 at init."""
    import torch
    def kl(p, q):
        p = p.clamp(1e-4, 1 - 1e-4); q = q.clamp(1e-4, 1 - 1e-4)
        return (p * torch.log(p / q) + (1 - p) * torch.log((1 - p) / (1 - q))).sum(1).mean()
    out = kl(yn, yn2)
    if yo2 is not None:
        out = out + kl(yo, yo2)
    return out


def dump(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(obj, open(path, 'w'), indent=1, ensure_ascii=False, default=float)
