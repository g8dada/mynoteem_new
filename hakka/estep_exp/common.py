"""Shared code for the 261208 E-step experiments (Stages A/B/C).

Data
  audio  : hakka/data/wav_sentence_first_10_songs/<SONG>/verse_NN.wav
  score  : hakka/data/expert_real_xml/<SONG>_verse_NN.xml
  GT     : /data/hakka/data_prep/csv_lyrics_wav/<SONG1>/verse_NN.csv  (manual per-syllable onsets, song 1, all 20 verses)
           (v1 of these experiments used /data/hakka/data/csv_lyrics_wav/verseNN.csv = verses 1-5 only)
  test   : song 1 (1_33-2HL-212B勸賭歌) is held out of ALL training; all 20 verses carry GT.
           Verses 1-5 were used to SELECT the E-step config in v1 -> verses 6-20 are the clean held-out test.

Conventions fixed here for every config (so comparisons differ in one thing only)
  * audio frame times = basic-pitch's own model_frames_to_time (NOT frame/86; that drifts ~0.2 s/30 s)
  * score pitches are moved to the SUNG octave (per-verse shift estimated from pyin f0)
"""
import csv
import difflib
import functools
import glob
import os
import sys

import numpy as np

ROOT = '/data/hakka/mynoteem_new'
sys.path.insert(0, os.path.join(ROOT, 'framedtw'))
from frame_dtw_align import parse_score_xml, discover_stems, stem_to_wav  # noqa: E402

AUDIO_ROOT = os.path.join(ROOT, 'hakka', 'data', 'wav_sentence_first_10_songs')
XML_DIR = os.path.join(ROOT, 'hakka', 'data', 'expert_real_xml')
MAN_DIR = os.path.join(ROOT, 'hakka', 'data', 'csv_manual_ground_truth', '1_33-2HL-212B勸賭歌')   # certified GT (12-11)
HCQT_DIR = os.path.join(ROOT, 'hakka', 'bp_hcqt_cache')
CACHE = os.path.join(ROOT, 'hakka', 'estep_exp', 'cache')
F0_DIR = os.path.join(CACHE, 'f0')
BP_DIR = os.path.join(CACHE, 'bp')
OUT = os.environ.get('ESTEP_OUT', os.path.join(ROOT, 'runs', '261208_estep_v2'))
ONNX_MODEL = '/data/hakka/basic-pitch/basic_pitch/saved_models/icassp_2022/nmp.onnx'

TEST_SONG = '1_33-2HL-212B勸賭歌'
GT_STEMS = [f'{TEST_SONG}_verse_{v:02d}' for v in range(1, 21)]
DEV_STEMS = GT_STEMS[:5]          # used for config selection in v1
HELD_STEMS = GT_STEMS[5:]         # never used for any decision
MIDI_LOW = 21
SR, HOP = 22050, 256
FILLERS = set('啊哪哦喔來呢也哇哩了')
NORM = {'喔': '哦'}


# ------------------------------------------------------------------ stems --
@functools.lru_cache(None)
def all_stems():
    out = []
    for wav in glob.glob(os.path.join(AUDIO_ROOT, '*', 'verse_*.wav')):
        stem = f'{os.path.basename(os.path.dirname(wav))}_{os.path.splitext(os.path.basename(wav))[0]}'
        if xml_path(stem) and os.path.isfile(os.path.join(HCQT_DIR, f'{stem}.npz')):
            out.append(stem)
    return sorted(out)


@functools.lru_cache(None)
def xml_path(stem):
    """Exact <stem>.xml, else an XML whose song name is a PREFIX of the stem's (song 9's wav folder
    carries an extra subtitle 山歌子 that the XML names lack) with the same verse number."""
    exact = os.path.join(XML_DIR, f'{stem}.xml')
    if os.path.isfile(exact):
        return exact
    base, vtag = stem.rsplit('_verse_', 1)
    for x in glob.glob(os.path.join(XML_DIR, f'*_verse_{vtag}.xml')):
        if base.startswith(os.path.basename(x).rsplit('_verse_', 1)[0]):
            return x
    return None


def wav_path(stem):
    return stem_to_wav(AUDIO_ROOT, stem)


def is_test_song(stem):
    return stem.startswith(TEST_SONG + '_verse_')


# song 6 verses 17-24: the revised XML (24 verses) no longer matches the 27-verse audio segmentation
# (v17 = 5.5 s audio vs 46 score notes, v19 = 11 s vs 80 notes) -> excluded from training everywhere.
EXCLUDE = {f'6_60-2HL-239B勸得好_verse_{v:02d}' for v in range(17, 25)}


def train_stems():
    return [s for s in all_stems() if not is_test_song(s) and s not in EXCLUDE]


# ---------------------------------------------------------- audio features --
def bp_frame_times(n):
    """basic-pitch model_frames_to_time (note_creation.py) — exact time of each output frame."""
    annot_n = (SR // HOP) * 2                       # 172
    audio_n = SR * 2 - HOP                          # 43844
    t = np.arange(n) * HOP / SR
    win = np.floor(np.arange(n) / annot_n)
    off = (HOP / SR) * (annot_n - audio_n / HOP) + 0.0018
    return t - off * win


@functools.lru_cache(maxsize=256)
def load_bp(stem):
    """Pretrained basic-pitch on the verse wav: note (T,88), onset (T,88), times (T,)."""
    z = np.load(os.path.join(BP_DIR, f'{stem}.npz'))
    return z['note'], z['onset'], bp_frame_times(len(z['note']))


@functools.lru_cache(maxsize=256)
def load_f0(stem, times_key=None):
    z = np.load(os.path.join(F0_DIR, f'{stem}.npz'))
    return z['midi'], z['vprob']


def f0_on_grid(stem, times):
    midi, vprob = load_f0(stem)
    idx = np.clip(np.round(np.asarray(times) * SR / HOP).astype(int), 0, len(midi) - 1)
    return midi[idx], vprob[idx]


def chroma_from_pitchmap(pm, base=MIDI_LOW):
    T, n = pm.shape
    ch = np.zeros((T, 12), np.float32)
    for i in range(n):
        ch[:, (base + i) % 12] = np.maximum(ch[:, (base + i) % 12], pm[:, i])
    return ch / (np.linalg.norm(ch, axis=1, keepdims=True) + 1e-9)


def chroma_from_f0(midi, vprob, sigma=0.5):
    T = len(midi)
    ch = np.zeros((T, 12), np.float32)
    ok = ~np.isnan(midi)
    pc = np.arange(12)
    d = (midi[ok, None] - pc[None, :]) % 12
    d = np.minimum(d, 12 - d)
    ch[ok] = np.exp(-d ** 2 / (2 * sigma ** 2)) * vprob[ok, None]
    return ch / (np.linalg.norm(ch, axis=1, keepdims=True) + 1e-9)


# ------------------------------------------------------------------ score --
@functools.lru_cache(maxsize=512)
def load_score(stem):
    notes, lyrics = parse_score_xml(xml_path(stem))
    return notes, lyrics


@functools.lru_cache(maxsize=512)
def octave_shift(stem):
    """Semitone shift (multiple of 12) moving the written score into the sung octave."""
    notes, _ = load_score(stem)
    midi, vprob = load_f0(stem)
    v = midi[(vprob > 0.5) & ~np.isnan(midi)]
    if len(v) < 20:
        return -12
    return int(12 * np.round((np.median(v) - np.median([p for _, _, p in notes])) / 12))


def render_score_chroma(notes, T):
    tick_max = max(t + d for t, d, _ in notes)
    S = np.zeros((T, 12), np.float32)
    for tick, dur, pit in notes:
        f0 = int(tick / tick_max * (T - 1))
        f1 = int((tick + dur) / tick_max * (T - 1))
        S[f0:max(f1, f0) + 1, pit % 12] = 1.0
    return S / (np.linalg.norm(S, axis=1, keepdims=True) + 1e-9), tick_max


# ------------------------------------------------------------- alignment --
def cost_matrix(stem, alpha, note_map=None, times=None):
    """alpha*C_f0 + (1-alpha)*C_pg   (alpha=0: posteriorgram only = framedtw; alpha=1: f0 only).
    note_map/times default to pretrained basic-pitch; pass a model's posteriorgram for the EM E-step."""
    if note_map is None:
        note_map, _, times = load_bp(stem)
    T = len(note_map)
    notes, _ = load_score(stem)
    S, tick_max = render_score_chroma(notes, T)
    C = np.zeros((T, T), np.float32)
    if alpha < 1:
        C += (1 - alpha) * (1.0 - chroma_from_pitchmap(note_map) @ S.T)
    if alpha > 0:
        m, vp = f0_on_grid(stem, times)
        C += alpha * (1.0 - chroma_from_f0(m, vp) @ S.T)
    return C, tick_max, times


def dtw_path(C):
    import librosa
    _, wp = librosa.sequence.dtw(C=C)
    return wp[::-1].copy()


def path_to_notes(wp, notes, tick_max, T, times, legacy_fps=None):
    """Map each score note through the warp path -> (onset_s, offset_s, score_frame)."""
    s2a = {}
    for ai, sj in wp:
        s2a.setdefault(int(sj), []).append(int(ai))
    sf = np.array(sorted(s2a))
    af = np.array([np.mean(s2a[k]) for k in sf])

    def f2t(x):
        a = np.interp(x, sf, af)
        return a / legacy_fps if legacy_fps else np.interp(a, np.arange(T), times)
    out = []
    for tick, dur, _ in notes:
        x0 = tick / tick_max * (T - 1)
        x1 = (tick + dur) / tick_max * (T - 1)
        on = f2t(x0)
        out.append((on, max(f2t(x1), on + 1e-3), x0))
    return out


def snap(onsets_s, pitches, onset_map, times, b_ms):
    """Bipartite per-pitch snapping (hakka/snap.py, 'Snapping Matters') on the exact frame grid."""
    sys.path.insert(0, os.path.join(ROOT, 'hakka'))
    from snap import _snap_pitch_bipartite
    T = len(times)
    out = list(onsets_s)
    if b_ms <= 0:
        return out
    B = int(round(b_ms / 1000 * (len(times) / (times[-1] - times[0]))))
    by = {}
    for i, p in enumerate(pitches):
        by.setdefault(p, []).append(i)
    for p, idx in by.items():
        k = p - MIDI_LOW
        if not 0 <= k < onset_map.shape[1]:
            continue
        idx = sorted(idx, key=lambda i: onsets_s[i])
        coarse = [int(np.clip(np.searchsorted(times, onsets_s[i]), 0, T - 1)) for i in idx]
        new = _snap_pitch_bipartite(coarse, onset_map[:, k], B, T)
        for i, f in zip(idx, new):
            out[i] = float(times[f])
    return out


def align_verse(stem, alpha=0.0, snap_ms=0, legacy=False, note_map=None, onset_map=None, times=None):
    """Full E-step for one verse. Returns dict(notes=[(on,off,sung_pitch)], path, C, score_frames)."""
    if note_map is None:
        note_map, onset_map, times = load_bp(stem)
    notes, _ = load_score(stem)
    C, tick_max, times = cost_matrix(stem, alpha, note_map, times)
    wp = dtw_path(C)
    m = path_to_notes(wp, notes, tick_max, len(C), times, legacy_fps=86 if legacy else None)
    sh = octave_shift(stem)
    pitches = [p + sh for _, _, p in notes]
    ons = [x[0] for x in m]
    if snap_ms > 0:
        ons = snap(ons, pitches, onset_map, times, snap_ms)
    # snapped onset moves the note; keep its duration
    out = [(on, max(off + (on - o0), on + 0.03), p) for (o0, off, _), on, p in zip(m, ons, pitches)]
    return dict(notes=out, path=wp, C=C, score_frames=[x[2] for x in m], times=times)


# -------------------------------------------------------------------- GT --
def _norm(c):
    return NORM.get(c, c)


GT_OFFSET_JSON = os.path.join(OUT, 'diag', 'gt_offset_xcorr.json')
GT_OFFSET_MIN = 0.15      # only verses whose taps are clearly shifted get corrected


@functools.lru_cache(None)
def gt_offsets():
    """Per-verse constant offset of the manual CSV vs the wav, estimated WITHOUT any model/DTW:
    the shift maximising the audio onset-strength at the tapped times (diag/gt_offset_xcorr.json).
    Applied only if |shift| > GT_OFFSET_MIN (song 1 v7,10,11,12,16,18,19,20); all others untouched."""
    import json
    if not os.path.isfile(GT_OFFSET_JSON):
        return {}
    d = json.load(open(GT_OFFSET_JSON))
    return {k: v for k, v in d.items() if abs(v) > GT_OFFSET_MIN}


def clean_gt_stems():
    """Verses whose manual CSV needed no correction."""
    return [s for s in GT_STEMS if s not in gt_offsets()]


@functools.lru_cache(maxsize=64)
def load_gt(stem):
    """Match manual syllable onsets to score notes by lyric.
    Returns dict(anchor_idx=[note idx], anchor_t=[sec], ref=[(on,off,sung_pitch)], interp=[bool])."""
    v = int(stem.rsplit('_verse_', 1)[1])
    rows = list(csv.DictReader(open(os.path.join(MAN_DIR, f'verse_{v:02d}.csv'))))
    off = gt_offsets().get(stem, 0.0)
    man = [(float(r['TIME']) + off, r['LABEL'].strip()) for r in rows]
    notes, lyrics = load_score(stem)
    lyr_idx = [i for i, l in enumerate(lyrics) if l]
    a = [_norm(lyrics[i]) for i in lyr_idx]
    b = [_norm(l) for _, l in man]
    pairs = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == 'equal' or (tag == 'replace' and i2 - i1 == j2 - j1 and
                              all(a[i] in FILLERS and b[j] in FILLERS
                                  for i, j in zip(range(i1, i2), range(j1, j2)))):
            pairs += list(zip(range(i1, i2), range(j1, j2)))
    anchor_idx = [lyr_idx[i] for i, _ in pairs]
    anchor_t = [man[j][0] for _, j in pairs]
    # monotonic check: drop anchors that break time order
    keep = [0] if anchor_idx else []
    for k in range(1, len(anchor_idx)):
        if anchor_t[k] > anchor_t[keep[-1]]:
            keep.append(k)
    anchor_idx = [anchor_idx[k] for k in keep]
    anchor_t = [anchor_t[k] for k in keep]
    ticks = np.array([t for t, _, _ in notes], float)
    at = ticks[anchor_idx]
    sh = octave_shift(stem)
    ref, interp = [], []
    for i, (tick, dur, p) in enumerate(notes):
        if i in anchor_idx:
            on = anchor_t[anchor_idx.index(i)]
        else:
            on = float(np.interp(tick, at, anchor_t))
        off = float(np.interp(tick + dur, at, anchor_t))
        if tick + dur > at[-1]:                     # past last anchor: extrapolate with last tempo
            sec_per_tick = (anchor_t[-1] - anchor_t[-2]) / max(1, at[-1] - at[-2])
            off = anchor_t[-1] + (tick + dur - at[-1]) * sec_per_tick
            if i not in anchor_idx and tick > at[-1]:
                on = anchor_t[-1] + (tick - at[-1]) * sec_per_tick
        ref.append((on, max(off, on + 0.05), p + sh))
        interp.append(i not in anchor_idx)
    return dict(anchor_idx=anchor_idx, anchor_t=anchor_t, ref=ref, interp=interp, n_manual=len(man))


def onset_errors(stem, onsets_s):
    """Signed onset error (est - manual) in seconds for each GT-anchored note."""
    g = load_gt(stem)
    return np.array([onsets_s[i] - t for i, t in zip(g['anchor_idx'], g['anchor_t'])])
