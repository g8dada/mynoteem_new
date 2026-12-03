# This software is for non-commercial use only.
# Commercial use requires a separate license.
# This software is covered by US Patent Application No. 63/312,219.

from .constants import *
import numpy as np
from dtw import *
import soundfile
from torch.utils.data import Dataset
from tqdm import tqdm
import random
import os
import json
from onsets_and_frames.mel import melspectrogram
from scipy.ndimage import gaussian_filter1d
from datetime import datetime
from onsets_and_frames.midi_utils import *
from onsets_and_frames.utils import *
import time
import librosa
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


def _parse_seg_key(flac):
    """Extract (sid_str, seg_idx, seg_key) from a flac path like .../mirst_401_seg3#0/mirst_401_seg3#0.flac."""
    basename = os.path.splitext(os.path.basename(flac))[0]  # mirst_401_seg3#0
    seg_key = basename.rsplit('#', 1)[0]                     # mirst_401_seg3
    parts = seg_key.split('_')                               # ['mirst', '401', 'seg3']
    sid_str = parts[1]
    seg_idx = int(parts[2][3:])                              # strip 'seg'
    return sid_str, seg_idx, seg_key


def _get_gt_notes_for_segment(gt_data, sid_str, seg_idx):
    """Return GT notes as (onset_s, offset_s, midi_int) relative to segment start."""
    seg_start = seg_idx * 15.0
    seg_end = (seg_idx + 1) * 15.0
    notes = []
    for note in gt_data.get(sid_str, []):
        onset, offset, midi = float(note[0]), float(note[1]), int(note[2])
        if seg_start <= onset < seg_end:
            notes.append((onset - seg_start, offset - seg_start, midi))
    return notes


def _visualize_notes(viz_dir, seg_key, history):
    """
    Piano-roll PNG, one row per epoch, stacked vertically. Overwritten each epoch.
    Per pitch, three stacked bars: GT (blue outline), pseudo-label = DTW-aligned MIDI (orange, upper
    half), model transcription = what the MODEL predicts (green, lower half). The model row is what
    test_adapter scores; the pseudo-label row is the E-step target — seeing both next to GT shows the
    model falling below its own targets across epochs.
    history: {epoch_tag: {'pred': [...], 'model': [...], 'gt': [(onset_s, offset_s, midi)]}}
    """
    os.makedirs(viz_dir, exist_ok=True)
    epochs = sorted(history.keys())
    n = len(epochs)
    fig, axes = plt.subplots(n, 1, figsize=(12, max(2.5 * n, 2.5)), squeeze=False)
    fig.suptitle(f'GT vs pseudo-label vs model transcription: {seg_key}', fontweight='bold', y=1.01)

    for row, tag in enumerate(epochs):
        ax = axes[row, 0]
        entry = history[tag]

        for (onset_s, offset_s, midi) in entry['gt']:
            ax.barh(midi, max(offset_s - onset_s, 0.05), left=onset_s,
                    height=0.85, fill=False, edgecolor='#1f77b4', linewidth=1.0)

        for (onset_s, offset_s, midi) in entry.get('pred', []):
            ax.barh(midi + 0.2, max(offset_s - onset_s, 0.05), left=onset_s,
                    height=0.35, color='#ff7f0e', alpha=0.9)

        for (onset_s, offset_s, midi) in entry.get('model', []):
            ax.barh(midi - 0.2, max(offset_s - onset_s, 0.05), left=onset_s,
                    height=0.35, color='#2ca02c', alpha=0.8)

        ax.set_xlim(0, 15)
        ax.set_ylim(MIN_MIDI - 1, MAX_MIDI + 1)
        _bd = entry.get('dtw', {}).get('bon_dist')
        _bd_str = f'\nBON={_bd:.4f}' if _bd is not None else ''
        ax.set_ylabel(f'{tag}{_bd_str}', fontsize=7)
        ax.tick_params(labelsize=6)
        if row < n - 1:
            ax.set_xticks([])
        else:
            ax.set_xlabel('time (s)', fontsize=8)

        if row == 0:
            ax.legend(handles=[
                Patch(facecolor='none', edgecolor='#1f77b4', linewidth=1.0, label='GT (MIR-ST500)'),
                Patch(facecolor='#ff7f0e', label='pseudo-label (E-step target)'),
                Patch(facecolor='#2ca02c', label='model transcription'),
            ], loc='upper right', fontsize=7)

    plt.tight_layout()
    out = os.path.join(viz_dir, f'{seg_key}.png')
    plt.savefig(out, dpi=100, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved viz: {out}')


def _visualize_diag(viz_dir, seg_key, onset_pred_pitch, aligned_onsets_pitch,
                    viz_tag, bon_dist=None,
                    pred_raw=None, pred_smooth=None,
                    label_raw=None, label_smooth=None,
                    gate=None, prod=None, offset=None, aligned_onset_t=None,
                    onset_thr=0.3, prod_thr=0.05, offset_thr=0.5,
                    sus=None, sus_pred_chroma=None, sus_gt_chroma=None,
                    aligned_offset_t=None, sus_thr=0.1,
                    unaligned_onsets_pitch=None):
    """
    Diagnostic figure saved as {seg_key}_diag_{viz_tag}.png.
    Top: chroma panels (pred / GT) + onset-probability heatmap with aligned onsets.
    When gate/prod/offset arrays are supplied (adapter), also adds:
      - sigma(onset) time-series (gate + product) with threshold lines + aligned-onset ticks
      - sigma(offset) time-series with the threshold line
    When sus_pred/gt chroma are supplied (duration-DTW diagnostic), also adds:
      - pred vs GT sustain chroma side-by-side in the compressed/binarized space the duration-DTW
        warp actually consumes -> block-structure mismatch is why the shared warp corrupts onset.
    When unaligned_onsets_pitch is supplied, adds a bottom panel:
      - onset count per pitch (unaligned MIDI vs DTW-aligned); identical bars == the DTW only
        re-timed notes (content preserved); a red-shaded pitch flags an add/drop/merge.
    """
    os.makedirs(viz_dir, exist_ok=True)
    is_adapter_viz = pred_smooth is not None
    has_probs = gate is not None
    has_sus = sus is not None
    has_sus_chroma = sus_pred_chroma is not None and sus_gt_chroma is not None
    bon_str = f'  |  BON dist: {bon_dist:.4f}' if bon_dist is not None else ''

    if is_adapter_viz:
        chroma = [(pred_raw,    'Pred — raw (peak-picked)'),
                  (pred_smooth, 'Pred — keep peak + tails (DTW input)'),
                  (label_raw,   'GT — raw (unaligned MIDI)'),
                  (label_smooth,'GT — keep peak + tails (DTW input)')]
    else:
        chroma = [(pred_raw,  'Model onset — chroma × compressed time (peak-picked)'),
                  (label_raw, f'Unaligned MIDI — chroma × compressed time (DTW_FACTOR={DTW_FACTOR})')]

    has_count = unaligned_onsets_pitch is not None
    heights = [1] * len(chroma) + [2]          # chroma rows + heatmap
    if has_probs:
        heights += [1.2, 1.2]                  # onset time-series + offset time-series
    if has_sus and has_sus_chroma:
        heights += [1.4]                       # pred vs GT sustain chroma pair
    if has_count:
        heights += [1.2]                       # onset count per pitch (content-preservation)
    fig = plt.figure(figsize=(14, max(9, sum(heights) * 1.4)))
    gs = fig.add_gridspec(len(heights), 2, height_ratios=heights)
    fig.suptitle(f'{seg_key} — {viz_tag}{bon_str}', fontsize=10, fontweight='bold')

    r = 0
    for data, title in chroma:
        ax = fig.add_subplot(gs[r, :]); r += 1
        im = ax.imshow(data.T, aspect='auto', origin='lower', cmap='hot',
                       vmin=0, vmax=max(data.max(), 1e-6), interpolation='nearest')
        ax.set_title(title, fontsize=8); ax.set_ylabel('chroma bin', fontsize=7)
        ax.tick_params(labelsize=6)
        plt.colorbar(im, ax=ax, fraction=0.02, pad=0.02)

    heatmap_ax = fig.add_subplot(gs[r, :]); r += 1
    im_h = heatmap_ax.imshow(onset_pred_pitch.T, aspect='auto', origin='lower',
                             cmap='hot', vmin=0, vmax=1.0, interpolation='nearest')
    plt.colorbar(im_h, ax=heatmap_ax, fraction=0.015, pad=0.01, label='onset probability')
    t_idx, f_idx = np.where(aligned_onsets_pitch)
    if len(t_idx) > 0:
        heatmap_ax.scatter(t_idx, f_idx, s=25, facecolors='none', edgecolors='lime',
                           linewidth=1.5, zorder=5, label='aligned onset (pseudo-label)')
        heatmap_ax.legend(fontsize=7, loc='upper right', markerscale=1.5)
    heatmap_ax.set_title('Onset probability heatmap + aligned onsets', fontsize=8)
    heatmap_ax.set_xlabel('time frame', fontsize=8)
    heatmap_ax.set_ylabel(f'pitch index (0 = MIDI {MIN_MIDI})', fontsize=8)
    heatmap_ax.tick_params(labelsize=6)

    if has_probs:
        # Onset probability over time: gate + product as lines, with horizontal threshold lines
        # and aligned-onset ticks (sharpness / timing / onset-vs-sustain).
        ax_on = fig.add_subplot(gs[r, :]); r += 1
        ax_on.plot(gate, color='tab:blue', lw=0.7,
                   label=f'σ(onset) gate  (max {gate.max():.2f}, %>{onset_thr}={100*(gate>onset_thr).mean():.1f})')
        ax_on.plot(prod, color='tab:orange', lw=0.7, alpha=0.85,
                   label=f'product onset  (max {prod.max():.2f}, %>{prod_thr}={100*(prod>prod_thr).mean():.2f})')
        ax_on.axhline(onset_thr, color='tab:blue', ls='--', lw=0.8)
        ax_on.axhline(prod_thr, color='tab:orange', ls='--', lw=0.8)
        if aligned_onset_t is not None and len(aligned_onset_t) > 0:
            ax_on.scatter(aligned_onset_t, [onset_thr] * len(aligned_onset_t), marker='^',
                          color='lime', s=20, zorder=5, label='aligned onset')
        ax_on.set_ylim(0, 1); ax_on.set_xlim(0, len(gate))
        ax_on.set_title('Onset probability over time (gate + product) + aligned onsets', fontsize=8)
        ax_on.set_ylabel('probability', fontsize=7)
        ax_on.legend(fontsize=6, loc='upper right'); ax_on.tick_params(labelsize=6)

        # Offset probability over time + horizontal threshold line.
        ax_off = fig.add_subplot(gs[r, :]); r += 1
        ax_off.plot(offset, color='tab:green', lw=0.7,
                    label=f'σ(offset)  (max {offset.max():.2f}, %>{offset_thr}={100*(offset>offset_thr).mean():.2f})')
        ax_off.axhline(offset_thr, color='tab:green', ls='--', lw=0.8)
        ax_off.set_ylim(0, 1); ax_off.set_xlim(0, len(offset))
        ax_off.set_title('Offset probability over time', fontsize=8)
        ax_off.set_xlabel('time frame', fontsize=8); ax_off.set_ylabel('probability', fontsize=7)
        ax_off.legend(fontsize=6, loc='upper right'); ax_off.tick_params(labelsize=6)

    if has_sus and has_sus_chroma:
        # The sustain chroma the duration-DTW warp actually consumes: pred vs GT, side by side.
        # Matching block structure (rising=onset, falling=offset) -> warp can read offsets;
        # mismatch / no gaps -> the shared warp is corrupted and onset alignment degrades.
        ax_sp = fig.add_subplot(gs[r, 0]); ax_sg = fig.add_subplot(gs[r, 1]); r += 1
        for ax, d, title in [(ax_sp, sus_pred_chroma, 'Pred sustain chroma (frame prob, pre-binarize; DTW warps >0.1)'),
                             (ax_sg, sus_gt_chroma, 'GT sustain chroma (duration-DTW feat)')]:
            im = ax.imshow(d.T, aspect='auto', origin='lower', cmap='hot',
                           vmin=0, vmax=max(d.max(), 1e-6), interpolation='nearest')
            ax.set_title(title, fontsize=8); ax.set_ylabel('chroma bin', fontsize=7)
            ax.set_xlabel('compressed time', fontsize=7); ax.tick_params(labelsize=6)
            plt.colorbar(im, ax=ax, fraction=0.02, pad=0.02)

    if has_count:
        # Onset count per pitch: unaligned MIDI vs DTW-aligned output. Identical bars mean the
        # DTW only re-timed notes (no add/drop/merge); a red-shaded pitch flags a count mismatch.
        ax_cnt = fig.add_subplot(gs[r, :]); r += 1
        un_c = unaligned_onsets_pitch.astype(bool).sum(axis=0)
        al_c = aligned_onsets_pitch.astype(bool).sum(axis=0)
        active = np.where((un_c > 0) | (al_c > 0))[0]
        x = np.arange(len(active)); w = 0.4
        ax_cnt.bar(x - w / 2, un_c[active], width=w, label='unaligned MIDI', color='tab:blue')
        ax_cnt.bar(x + w / 2, al_c[active], width=w, label='aligned (DTW out)', color='tab:red')
        for i, c in enumerate(active):
            if un_c[c] != al_c[c]:
                ax_cnt.axvspan(i - 0.5, i + 0.5, color='red', alpha=0.15)
        ax_cnt.set_xticks(x)
        ax_cnt.set_xticklabels([str(int(c + MIN_MIDI)) for c in active], fontsize=6, rotation=90)
        ax_cnt.set_xlabel('MIDI pitch', fontsize=8); ax_cnt.set_ylabel('onset count', fontsize=7)
        ax_cnt.set_title(f'onset count per pitch — identical bars = content preserved '
                         f'(unaligned={int(un_c.sum())}, aligned={int(al_c.sum())})', fontsize=8)
        ax_cnt.legend(fontsize=7); ax_cnt.tick_params(labelsize=6)

    plt.tight_layout()
    out = os.path.join(viz_dir, f'{seg_key}_diag_{viz_tag}.png')
    plt.savefig(out, dpi=100, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved diag viz: {out}')


def _compute_cqt(audio_short):
    """Resample ShortTensor audio (16 kHz) and compute CQT for AMTAdapter caching."""
    audio_np = audio_short.float().numpy() / 32768.0
    audio_44k = librosa.resample(audio_np, orig_sr=SAMPLE_RATE, target_sr=44100)
    fmin = librosa.midi_to_hz(36)  # MIDI_LOW = 36
    cqt_mag = np.abs(librosa.cqt(
        audio_44k, sr=44100, hop_length=1024,
        fmin=fmin, n_bins=168, bins_per_octave=24,
    ))
    return torch.from_numpy(cqt_mag).float()  # (168, T_cqt)


def _atomic_torch_save(obj, path):
    """Write a .pt cache atomically so a concurrent reader never sees a half-written file.
    Saves to a per-process temp in the same directory, then os.replace (atomic on one filesystem)."""
    tmp = f'{path}.tmp.{os.getpid()}'
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _nearest_free_frame(col, center):
    """Frame index nearest to `center` where the per-pitch onset occupancy `col` is 0.

    Used by content-preserving DTW placement (KEEP_MIDI_CONTENT=1): when two unaligned
    onsets of the same pitch warp onto the same frame, the second is bumped to the nearest
    free frame so the two notes stay two notes instead of merging into one. Searches
    outward symmetrically (prefers the earlier frame on ties). Returns `center` unchanged
    only if the whole column is occupied — impossible in practice since frames >> notes."""
    if not col[center]:
        return center
    T = len(col)
    for d in range(1, T):
        lo = center - d
        if lo >= 0 and not col[lo]:
            return lo
        hi = center + d
        if hi < T and not col[hi]:
            return hi
    return center


def _soft_dtw_path(x, y, gamma):
    """Hard warping path (index1=x, index2=y) from a soft-DTW accumulation (pure numpy).

    DTW's min recursion is replaced by soft-min_gamma (log-sum-exp): gamma->0 recovers hard DTW,
    larger gamma regularizes the warp toward the diagonal (penalizes 'collapse many frames onto
    one'). Matches dtw-python's defaults so gamma->0 is byte-identical to dtw(..., 'euclidean'):
    euclidean (sqrt) local cost + the symmetric2 step pattern (diagonal weighted 2x). We backtrack
    one hard path, so the downstream get_matches placement is unchanged. Vectorized over
    anti-diagonals for speed. x:(n,d), y:(m,d)."""
    n, m = len(x), len(y)
    D = np.sqrt(((x[:, None, :] - y[None, :, :]) ** 2).sum(-1))   # (n, m) euclidean local cost
    g = max(float(gamma), 1e-9)
    INF = 1e18
    R = np.full((n + 1, m + 1), INF)
    R[0, 0] = 0.0
    for d in range(2, n + m + 1):                           # anti-diagonal i+j=d (1-indexed grid)
        i_lo = max(1, d - m); i_hi = min(n, d - 1)
        if i_lo > i_hi:
            continue
        ii = np.arange(i_lo, i_hi + 1); jj = d - ii
        dij = D[ii - 1, jj - 1]
        a = R[ii - 1, jj] + dij           # vertical  (+d)
        b = R[ii - 1, jj - 1] + 2 * dij   # diagonal  (+2d, symmetric2)
        c = R[ii, jj - 1] + dij           # horizontal(+d)
        mn = np.minimum(np.minimum(a, b), c)
        R[ii, jj] = mn - g * np.log(np.exp(-(a - mn) / g) + np.exp(-(b - mn) / g) + np.exp(-(c - mn) / g))
    i, j = n, m
    pi, pj = [], []
    while i > 0 and j > 0:
        pi.append(i - 1); pj.append(j - 1)
        dij = D[i - 1, j - 1]
        k = int(np.argmin([R[i - 1, j] + dij, R[i - 1, j - 1] + 2 * dij, R[i, j - 1] + dij]))
        if k == 0:
            i -= 1
        elif k == 1:
            i -= 1; j -= 1
        else:
            j -= 1
    return np.array(pi[::-1]), np.array(pj[::-1])


def _precompute_pt(args):
    """Worker function (module-level for pickling) that computes and saves one .pt cache.

    Called in parallel by load_pts when cache files are missing.  Only handles
    adapter-mode (instruments=[]) because that is the only case that needs the
    expensive librosa CQT.  Idempotent: skips files that already exist.
    """
    flac, tsv, cache_path, is_zero, conversion_map = args
    if os.path.isfile(cache_path):
        return  # another worker finished it first
    try:
        audio_raw, sr = soundfile.read(flac, dtype='int16')
        if len(audio_raw.shape) == 2:
            audio_raw = audio_raw.astype(float).mean(axis=1).astype(np.int16)
        audio_t = torch.ShortTensor(audio_raw)
        data = {'audio': audio_t, 'cqt': _compute_cqt(audio_t)}
        if is_zero:
            midi = np.loadtxt(tsv, delimiter='\t', skiprows=1, ndmin=2)
            data['unaligned_label'] = midi_to_frames(midi, [], conversion_map=conversion_map)
            data['path'] = cache_path.replace('.pt', '.flac')
        _atomic_torch_save(data, cache_path)
    except Exception as exc:
        print(f'Warning: _precompute_pt failed for {flac}: {exc}')


# CQT frame-rate conversion factor: (44100 Hz / 1024 hop) / 16000 Hz
_CQT_RATIO = 44100 / (SAMPLE_RATE * 1024)  # ≈ 0.002693 CQT frames per 16 kHz sample


def _load_basic_pitch_pred(bp_dir, flac, n_instruments, t_mel):
    """(B) Load a precomputed basic-pitch posteriorgram for one #0 clip, shaped like the
    trainable model's E-step output so the existing DTW alignment runs unchanged.

    basic-pitch emits per-pitch-per-frame `note` and `onset` maps over the SAME 88 keys
    (MIDI 21-108) as OnsetsAndFrames, at ~86 fps. We interpolate both to the pipeline mel
    grid (t_mel frames) and drop the 88-key onset into the pitch-only (last N_KEYS) block
    of a zero (t_mel, N_KEYS*(n_instruments+1)) onset tensor; frame stays 88-wide (the
    non-adapter path reads frame via [:, -N_KEYS:], i.e. the whole thing).

    Cache is produced by basic_pitch/precompute_noteem_frames.py and keyed by the clip
    stem ('<group>#0'). Returns (onset_pred, frame_pred) float tensors, or None if there
    is no cache for this clip (caller then falls back to model inference).
    """
    stem = os.path.basename(flac).rsplit('.', 1)[0]      # '<group>#0'
    path = os.path.join(bp_dir, stem + '.npz')
    if not os.path.isfile(path):
        return None
    with np.load(path) as npz:
        note = npz['note'].astype(np.float32)            # (T_bp, 88) frame posterior
        onset = npz['onset'].astype(np.float32)          # (T_bp, 88) onset posterior

    def _interp_time(x):                                  # (T_bp, 88) -> (t_mel, 88)
        xt = torch.from_numpy(x).T.unsqueeze(0)          # (1, 88, T_bp)
        xt = torch.nn.functional.interpolate(
            xt, size=t_mel, mode='linear', align_corners=False)
        return xt.squeeze(0).T.contiguous()              # (t_mel, 88)

    frame_pred = _interp_time(note)                      # (t_mel, 88)
    onset_88 = _interp_time(onset)                       # (t_mel, 88)
    total_cols = (n_instruments + 1) * N_KEYS
    onset_pred = torch.zeros(t_mel, total_cols, dtype=torch.float32)
    onset_pred[:, -N_KEYS:] = onset_88                   # pitch-only block; instrument blocks stay 0
    return onset_pred, frame_pred


class EMDATASET(Dataset):
    def __init__(self,
                 audio_path='NoteEM_audio',
                 labels_path='NoteEm_labels',
                 groups=None, sequence_length=None, seed=42, device=DEFAULT_DEVICE,
                 instrument_map=None, update_instruments=False, transcriber=None,
                 conversion_map=None):
        self.audio_path = audio_path
        self.labels_path = labels_path
        self.sequence_length = sequence_length
        self.device = device
        self.random = np.random.RandomState(seed)
        self.groups = groups
        self.conversion_map = conversion_map
        self.file_list = self.files(self.groups)
        if instrument_map is None:
            self.get_instruments()
        else:
            self.instruments = instrument_map
            if update_instruments:
                self.add_instruments()
        self.transcriber = transcriber
        self._notes_history = {}
        self.load_pts(self.file_list)
        self.data = []
        print('Reading files...')
        for input_files in tqdm(self.file_list):
            data = self.pts[input_files[0]]
            audio_len = len(data['audio'])
            minutes = audio_len // (SAMPLE_RATE * 60)
            copies = max(1, minutes)
            for _ in range(copies):
                self.data.append(input_files)
        random.shuffle(self.data)

    def __len__(self):
        return len(self.data)

    def files(self, groups):
        self.path = self.audio_path
        tsvs_path = self.labels_path
        res = []
        good_ids = list(range(2075, 2084))
        # good_ids += list(range(1817, 1820))
        # good_ids += list(range(2202, 2205))
        # good_ids += list(range(2415, 2418))
        # good_ids += list(range(2504, 2508))
        for group in groups:
            tsvs = os.listdir(tsvs_path + '/' + group)
            tsvs = sorted(tsvs)
            for shft in range(-5, 6):
                curr_fls_pth = self.path + '/' + group + '#{}'.format(shft)
                fls = os.listdir(curr_fls_pth)
                fls = sorted(fls)
                for f, t in zip(fls, tsvs):
                    # #### MusicNet
                    if 'MusicNet' in group:
                        if all([str(elem) not in f for elem in good_ids]):
                            continue
                    res.append((curr_fls_pth + '/' + f, tsvs_path + '/' + group + '/' + t))
        return res

    def get_instruments(self):
        instruments = set()
        for _, f in self.file_list:
            print('loading midi from', f)
            events = np.loadtxt(f, delimiter='\t', skiprows=1, ndmin=2)
            curr_instruments = set(events[:, -1])
            instruments = instruments.union(curr_instruments)
        instruments = [int(elem) for elem in instruments if elem < 115]
        instruments = list(set(instruments))
        if 0 in instruments:
            piano_ind = instruments.index(0)
            instruments.pop(piano_ind)
            instruments.insert(0, 0)
        self.instruments = instruments
        self.instruments = list(set(self.instruments) - set(range(88, 104)) - set(range(112, 150)))
        print('Dataset instruments:', self.instruments)
        print('Total:', len(self.instruments), 'instruments')

    def add_instruments(self):
        for _, f in self.file_list:
            events = np.loadtxt(f, delimiter='\t', skiprows=1, ndmin=2)
            curr_instruments = set(events[:, -1])
            new_instruments = curr_instruments - set(self.instruments)
            self.instruments += list(new_instruments)
        instruments = [int(elem) for elem in self.instruments if (elem < 115)]
        self.instruments = instruments

    def __getitem__(self, index):
        data = self.load(*self.data[index])
        result = dict(path=data['path'])
        midi_length = len(data['label'])
        n_steps = self.sequence_length // HOP_LENGTH
        step_begin = self.random.randint(midi_length - n_steps) if midi_length > n_steps else 0
        step_end = step_begin + n_steps
        begin = step_begin * HOP_LENGTH
        end = begin + self.sequence_length
        result['audio'] = data['audio'][begin:end]
        diff = self.sequence_length - len(result['audio'])
        result['audio'] = torch.cat((result['audio'], torch.zeros(diff, dtype=result['audio'].dtype)))
        result['audio'] = result['audio'].to(self.device)

        if len(self.instruments) == 0 and 'cqt' in data:
            _cqt_full = data['cqt']                          # (168, T_cqt_full)
            _cqt_start = int(begin * _CQT_RATIO)
            _cqt_len = int(self.sequence_length * _CQT_RATIO) + 2  # fixed size, +2 safety
            _cqt_end = _cqt_start + _cqt_len
            _slice = _cqt_full[:, _cqt_start:min(_cqt_end, _cqt_full.shape[1])]
            _right_pad = _cqt_len - _slice.shape[1]
            if _right_pad > 0:
                _slice = torch.nn.functional.pad(_slice, (0, _right_pad))
            result['cqt'] = _slice.to(self.device)           # (168, _cqt_len)
        result['label'] = data['label'][step_begin:step_end, ...]
        label_len = result['label'].shape[0]
        if label_len < n_steps:
            pad = torch.zeros(n_steps - label_len, *result['label'].shape[1:], dtype=result['label'].dtype)
            result['label'] = torch.cat([result['label'], pad], dim=0)
        result['label'] = result['label'].to(self.device)
        if 'velocity' in data:
            vel = data['velocity'][step_begin:step_end, ...]
            if vel.shape[0] < n_steps:
                pad = torch.zeros(n_steps - vel.shape[0], *vel.shape[1:], dtype=vel.dtype)
                vel = torch.cat([vel, pad], dim=0)
            result['velocity'] = vel.to(self.device).float() / 128.

        result['audio'] = result['audio'].float()
        result['audio'] = result['audio'].div_(32768.0)
        result['onset'] = (result['label'] == 3).float()
        result['offset'] = (result['label'] == 1).float()
        result['frame'] = (result['label'] > 1).float()

        if 'onset_mask' in data:
            om = data['onset_mask'][step_begin:step_end, ...].to(self.device).float()
            if om.shape[0] < n_steps:
                pad = torch.ones(n_steps - om.shape[0], *om.shape[1:], device=self.device)
                om = torch.cat([om, pad], dim=0)
            result['onset_mask'] = om
        if 'frame_mask' in data:
            fm = data['frame_mask'][step_begin:step_end, ...].to(self.device).float()
            if fm.shape[0] < n_steps:
                pad = torch.ones(n_steps - fm.shape[0], *fm.shape[1:], device=self.device)
                fm = torch.cat([fm, pad], dim=0)
            result['frame_mask'] = fm


        shape = result['frame'].shape
        keys = N_KEYS
        new_shape = shape[: -1] + (shape[-1] // keys, keys)
        # frame and offset currently do not differentiate between instruments,
        # so we compress them across instrument and save a copy of the original,
        # as 'big_frame' and 'big_offset'
        result['big_frame'] = result['frame']
        result['frame'], _ = result['frame'].reshape(new_shape).max(axis=-2)
        result['big_offset'] = result['offset']
        result['offset'], _ = result['offset'].reshape(new_shape).max(axis=-2)

        # Unaligned MIDI onsets for softDTW M-step loss (adapter mode only).
        # Always included so all batch items have the same keys for default_collate.
        # Items without unaligned_label get zeros; run_on_batch skips softDTW for those.
        if 'unaligned_label' in data:
            ul = data['unaligned_label'][step_begin:step_end, -N_KEYS:].float()
            if ul.shape[0] < n_steps:
                pad = torch.zeros(n_steps - ul.shape[0], N_KEYS, dtype=torch.float32)
                ul = torch.cat([ul, pad], dim=0)
            result['unaligned_onset'] = (ul == 3).float().to(self.device)
        else:
            result['unaligned_onset'] = torch.zeros(n_steps, N_KEYS,
                                                    dtype=torch.float32, device=self.device)

        return result

    def load(self, audio_path, tsv_path):
        data = self.pts[audio_path]
        if len(data['audio'].shape) > 1:
            data['audio'] = (data['audio'].float().mean(dim=-1)).short()
        if 'label' in data:
            return data
        else:
            piece, part = audio_path.split('/')[-2:]
            piece_split = piece.split('#')
            if len(piece_split) == 2:
                piece, shift1 = piece_split
            else:
                piece, shift1 = '#'.join(piece_split[:2]), piece_split[-1]
            part_split = part.split('#')
            if len(part_split) == 2:
                part, shift2 = part_split
            else:
                part, shift2 = '#'.join(part_split[:2]), part_split[-1]
            shift2, _ = shift2.split('.')
            assert shift1 == shift2
            shift = shift1
            assert shift != 0
            orig = audio_path.replace('#{}'.format(shift), '#0')
            res = {}
            res['label'] = shift_label(self.pts[orig]['label'], int(shift))
            res['path'] = audio_path
            res['audio'] = data['audio']
            if 'cqt' in data:
                res['cqt'] = data['cqt']
            if 'velocity' in self.pts[orig]:
                res['velocity'] = shift_label(self.pts[orig]['velocity'], int(shift))
            if 'onset_mask' in self.pts[orig]:
                res['onset_mask'] = shift_label(self.pts[orig]['onset_mask'], int(shift))
            if 'frame_mask' in self.pts[orig]:
                res['frame_mask'] = shift_label(self.pts[orig]['frame_mask'], int(shift))
            return res

    def load_pts(self, files):
        self.pts = {}
        _adapter_mode = len(self.instruments) == 0

        # --- Parallel CQT pre-computation (adapter mode only, first run) -------
        # For clips that have no .pt cache yet, compute CQT (and MIDI labels for
        # #0 clips) in parallel across CPU cores.  Subsequent calls hit the cache
        # immediately.  Results are identical to sequential computation.
        if _adapter_mode:
            _todo = []
            for flac, tsv in files:
                _cp = self.labels_path + '/' + flac.split('/')[-1].replace('.flac', '.pt')
                if not os.path.isfile(_cp):
                    _todo.append((flac, tsv, _cp, '#0' in flac, self.conversion_map))
            if _todo:
                import multiprocessing
                from concurrent.futures import ThreadPoolExecutor
                _n_workers = min(max(1, multiprocessing.cpu_count() - 1), 8)
                print(f'Pre-computing {len(_todo)} missing .pt caches '
                      f'({_n_workers} workers)...')
                with ThreadPoolExecutor(max_workers=_n_workers) as _exe:
                    list(tqdm(_exe.map(_precompute_pt, _todo), total=len(_todo),
                               desc='CQT cache'))
                print('CQT pre-computation complete.')
        # -----------------------------------------------------------------------

        print('loading pts...')
        for flac, tsv in tqdm(files):
            print('flac, tsv', flac, tsv)
            _cache_path = self.labels_path + '/' + flac.split('/')[-1].replace('.flac', '.pt')
            _cache_valid = False
            _adapter_mode = len(self.instruments) == 0
            _cached = None
            if os.path.isfile(_cache_path):
                try:
                    _cached = torch.load(_cache_path, weights_only=False)
                except Exception:
                    _cached = None   # concurrent remove / half-written file (parallel run): treat as cache miss
            if _cached is not None:
                _needs_cqt = _adapter_mode and 'cqt' not in _cached
                if 'unaligned_label' in _cached:
                    _expected_cols = (len(self.instruments) + 1) * N_KEYS
                    if _cached['unaligned_label'].shape[-1] != _expected_cols:
                        print(f'Cache column mismatch for {flac}: '
                              f'{_cached["unaligned_label"].shape[-1]} vs {_expected_cols}, regenerating.')
                        try:
                            os.remove(_cache_path)
                        except FileNotFoundError:
                            pass  # another concurrent run already removed/regenerated it
                    elif _needs_cqt:
                        print(f'Cache missing CQT for {flac}, regenerating.')
                        try:
                            os.remove(_cache_path)
                        except FileNotFoundError:
                            pass  # another concurrent run already removed/regenerated it
                    else:
                        if 'path' not in _cached:
                            _cached['path'] = _cache_path.replace('.pt', '.flac')
                        self.pts[flac] = _cached
                        _cache_valid = True
                else:
                    if _needs_cqt:
                        print(f'Cache missing CQT for {flac}, regenerating.')
                        try:
                            os.remove(_cache_path)
                        except FileNotFoundError:
                            pass  # another concurrent run already removed/regenerated it
                    else:
                        self.pts[flac] = _cached
                        _cache_valid = True
            if not _cache_valid:
                audio, sr = soundfile.read(flac, dtype='int16')
                if len(audio.shape) == 2:
                    audio = audio.astype(float).mean(axis=1)
                else:
                    audio = audio.astype(float)
                audio = audio.astype(np.int16)
                assert sr == SAMPLE_RATE
                audio = torch.ShortTensor(audio)
                if '#0' not in flac:
                    assert '#' in flac
                    data = {'audio': audio}
                    if _adapter_mode:
                        data['cqt'] = _compute_cqt(audio)
                    self.pts[flac] = data
                    _atomic_torch_save(data,
                               self.labels_path + '/' + flac.split('/')[-1]
                               .replace('.flac', '.pt').replace('.mp3', '.pt'))
                    continue
                midi = np.loadtxt(tsv, delimiter='\t', skiprows=1, ndmin=2)
                unaligned_label = midi_to_frames(midi, self.instruments, conversion_map=self.conversion_map)
                data = dict(path=self.labels_path + '/' + flac.split('/')[-1],
                            audio=audio, unaligned_label=unaligned_label)
                if _adapter_mode:
                    data['cqt'] = _compute_cqt(audio)
                _atomic_torch_save(data, self.labels_path + '/' + flac.split('/')[-1]
                               .replace('.flac', '.pt').replace('.mp3', '.pt'))
                self.pts[flac] = data

    '''
    Update labels. 
    POS, NEG - pseudo labels positive and negative thresholds.
    PITCH_POS - pseudo labels positive thresholds for the pitch-only classes.
    first - is this the first labelling iteration.
    update - should the labels indeed be updated - if not, just saves the output.
    BEST_BON - if true, will update labels only if the bag of notes distance between the unaligned midi and the prediction improved.
    Bag of notes distance is computed based on pitch only.
    '''
    def update_pts(self, transcriber, POS=1.1, NEG=-0.001, FRAME_POS=0.5,
                   to_save=None, first=False, update=True, BEST_BON=False,
                   viz_dir=None, viz_keys=None, viz_tag='',
                   gt_json_path=None, notes_json_path=None):
        print('Updating pts...')
        print('POS, NEG', POS, NEG)
        if to_save is not None:
            os.makedirs(to_save, exist_ok=True)
        _viz_keys = set(viz_keys) if viz_keys is not None else set()
        _gt_data = {}
        if gt_json_path is not None and _viz_keys:
            try:
                with open(gt_json_path) as f:
                    _gt_data = json.load(f)
            except Exception as e:
                print(f'Warning: could not load GT JSON: {e}')

        # Detect whether the transcriber is an AMTAdapter so we can pass raw audio
        # instead of a pre-computed mel spectrogram.
        from onsets_and_frames.transcriber import AMTAdapter
        from torch.nn import DataParallel
        _inner = transcriber.module if isinstance(transcriber, DataParallel) else transcriber
        _is_adapter = isinstance(_inner, AMTAdapter)

        # --- (B) basic-pitch E-step ------------------------------------------
        # When BASIC_PITCH_ESTEP points at a precomputed-posteriorgram dir, use basic-pitch's
        # per-pitch-per-frame onset/frame maps as the DTW alignment source instead of the
        # trainable model's output. basic-pitch speaks the SAME 88-key per-pitch language as
        # OnsetsAndFrames, so this runs through the NON-adapter decode path only; adapter_mode
        # keeps its own AST E-step. Default off -> both existing modes byte-identical.
        _bp_dir = os.environ.get('BASIC_PITCH_ESTEP', '')
        _bp_estep = bool(_bp_dir) and not _is_adapter
        if _bp_dir and _is_adapter:
            print('[basic-pitch E-step] ignored: BASIC_PITCH_ESTEP is non-adapter only '
                  '(adapter_mode=True uses its own AST E-step).')
        elif _bp_estep:
            print(f'[basic-pitch E-step] using precomputed posteriorgrams from {_bp_dir}')

        # The E-step is pure inference, so force the model into eval() mode:
        #   - BatchNorm then normalises with the pretrained running_mean/var instead
        #     of per-batch statistics. In train() mode the adapter's EffNet BN layers
        #     would make each clip's prediction depend on its batch-mates, and would
        #     overwrite the pretrained running stats on every forward (no_grad does
        #     NOT prevent that update) — corrupting the backbone over the EM loop.
        #   - Dropout is disabled, so pseudo-labels are deterministic.
        # Scoped to the adapter path to keep adapter_mode=False byte-identical to the
        # original pipeline. _inner is the underlying module shared by both the raw
        # transcriber and its DataParallel wrapper, so this covers every inference
        # site below (batched E-step, per-clip fallback, and long-audio split).
        _restore_train = _is_adapter and _inner.training
        if _is_adapter:
            _inner.eval()

        # --- Batched GPU inference for adapter E-step -------------------------
        # Pre-compute onset/frame predictions for all #0 clips in mini-batches,
        # then do the CPU-heavy DTW alignment sequentially below.  Results are
        # bit-identical to the original per-clip loop (eval mode, no_grad).
        _pred_cache = {}  # {flac: (onset_cpu (T,88), frame_cpu (T,88))}
        # Optional on-disk prediction cache (env ESTEP_PRED_CACHE). The model is frozen in the
        # E-step-only harness, so epoch-1 predictions are identical across alignment experiments;
        # caching them lets many DTW variants replay without re-running GPU inference. Default
        # unset -> no caching, byte-identical to before (train.py never sets it).
        _pc_file = os.environ.get('ESTEP_PRED_CACHE', '')
        _pc_loaded = False
        if _is_adapter and _pc_file and os.path.isfile(_pc_file):
            try:
                _pred_cache = torch.load(_pc_file)
                _pc_loaded = True
                print(f'[pred-cache] loaded {len(_pred_cache)} predictions from {_pc_file} (skipping inference)')
            except Exception as _e:
                print(f'[pred-cache] load failed ({_e}); recomputing')
                _pred_cache = {}
        if _is_adapter and not _pc_loaded:
            _pts_list = [(f, d) for f, d in self.pts.items()
                         if 'unaligned_label' in d]
            _ESTEP_BATCH = 16
            print(f'E-step batched GPU inference: {len(_pts_list)} clips '
                  f'(batch={_ESTEP_BATCH})')
            for _i in range(0, len(_pts_list), _ESTEP_BATCH):
                _batch = _pts_list[_i: _i + _ESTEP_BATCH]
                try:
                    # audio is ignored inside forward() when CQT is provided,
                    # so pad to a common length to satisfy torch.stack.
                    _audios = [d['audio'].float() / 32768. for _, d in _batch]
                    _alens = [a.shape[0] for a in _audios]
                    _max_alen = max(_alens)
                    _batch_audio = torch.stack(
                        [torch.nn.functional.pad(a, (0, _max_alen - a.shape[0]))
                         for a in _audios]
                    ).cuda()
                    _cqt_list = [
                        d['cqt'].cuda() if d.get('cqt') is not None else None
                        for _, d in _batch
                    ]
                    # Pass real per-clip lengths so each clip is interpolated to its OWN mel length;
                    # padding to _max_alen above is only for stacking. Without clip_lengths the
                    # shorter clips would be time-stretched to the padded length -> labels land late.
                    _o_all, _, _, _f_all, _ = _inner(_batch_audio, cqt=_cqt_list, clip_lengths=_alens)
                    _o_all = _o_all.detach().cpu()
                    _f_all = _f_all.detach().cpu()
                    for _j, (_flac, _) in enumerate(_batch):
                        _tmel_j = max(1, (_alens[_j] - 1) // HOP_LENGTH + 1)
                        _pred_cache[_flac] = (_o_all[_j][:_tmel_j], _f_all[_j][:_tmel_j])
                    del _batch_audio, _o_all, _f_all
                except Exception as _exc:
                    print(f'Batch inference failed ({_exc}), falling back per-clip')
                    for _flac, _d in _batch:
                        _a = _d['audio'].float() / 32768.
                        _a_cu = _a.unsqueeze(0).cuda()
                        _c = _d.get('cqt')
                        _c_cu = _c.unsqueeze(0).cuda() if _c is not None else None
                        _o, _, _, _f, _ = _inner(_a_cu, cqt=_c_cu)
                        _pred_cache[_flac] = (
                            _o.detach().squeeze().cpu(),
                            _f.detach().squeeze().cpu(),
                        )
                        del _a_cu, _c_cu, _o, _f
                torch.cuda.empty_cache()

            if _pc_file:   # persist predictions for replay by later alignment experiments
                try:
                    _atomic_torch_save(_pred_cache, _pc_file)
                    print(f'[pred-cache] saved {len(_pred_cache)} predictions to {_pc_file}')
                except Exception as _e:
                    print(f'[pred-cache] save failed: {_e}')

            # --- Aggregate onset-gate stats over ALL clips (the representative fade signal;
            #     the 10 viz clips are only a sample). Recovered gate = max onset / max frame. ---
            if _pred_cache:
                _gmax, _gfrac = [], []
                for _o, _f in _pred_cache.values():
                    _on = _o.numpy()[:, -N_KEYS:].max(axis=1)
                    _fr = _f.numpy()[:, -N_KEYS:].max(axis=1)
                    _g = np.clip(_on / (_fr + 1e-9), 0.0, 1.0)
                    _gmax.append(float(_g.max())); _gfrac.append(float((_g > 0.3).mean()))
                _agg = {'onset_gate_mean_max': float(np.mean(_gmax)),
                        'onset_gate_median_max': float(np.median(_gmax)),
                        'onset_gate_mean_frac_gt_0.3': float(np.mean(_gfrac)),
                        'n_clips': len(_gmax)}
                print(f"[probs-aggregate] {viz_tag or 'epoch?'}: onset_gate "
                      f"mean_max={_agg['onset_gate_mean_max']:.3f} "
                      f"median_max={_agg['onset_gate_median_max']:.3f} "
                      f"mean_frac>0.3={_agg['onset_gate_mean_frac_gt_0.3']:.4f} (n={_agg['n_clips']})")
                if viz_dir is not None:
                    try:
                        _sp = os.path.join(os.path.dirname(viz_dir.rstrip('/')), 'probs_summary.json')
                        _all = json.load(open(_sp)) if os.path.isfile(_sp) else {}
                        _all[viz_tag or 'epoch?'] = _agg
                        json.dump(_all, open(_sp, 'w'), indent=2)
                    except Exception as _e:
                        print(f'Warning: probs_summary write failed: {_e}')
        # ----------------------------------------------------------------------

        print('there are', len(self.pts), 'pts')
        for flac, data in self.pts.items():
            if 'unaligned_label' not in data:
                continue
            _bp_pred = None
            if _bp_estep:
                # (B) Use basic-pitch's cached posteriorgram as the alignment source. No
                # trainable-model inference runs in the E-step; the model is only updated
                # in the M-step. Falls back to model inference if a clip has no cache.
                _t_mel = (len(data['audio']) - 1) // HOP_LENGTH + 1
                _bp_pred = _load_basic_pitch_pred(_bp_dir, flac, len(self.instruments), _t_mel)
                if _bp_pred is None:
                    print(f'[basic-pitch E-step] no cache for {os.path.basename(flac)}; '
                          f'falling back to model inference')
            if _bp_pred is not None:
                onset_pred, frame_pred = _bp_pred   # (T_mel, N_KEYS*(n_inst+1)), (T_mel, 88)
                # basic-pitch has no velocity head. Use zeros at the ONSET width
                # (N_KEYS*(n_inst+1)), not frame width (88): the non-adapter velocity head
                # outputs onset width, and data['velocity'] must match it for the M-step
                # reshape. (velocity_pred=None -> zeros(frame.shape) would be 88-wide and
                # mismatch when n_inst>0. Velocity is frozen in non-adapter mode anyway.)
                velocity_pred = torch.zeros_like(onset_pred)
                audio_inp = None
            elif _is_adapter and flac in _pred_cache:
                # Fast path: use pre-computed predictions from the batched phase.
                onset_pred = _pred_cache[flac][0]   # (T_mel, 88) CPU
                frame_pred = _pred_cache[flac][1]   # (T_mel, 88) CPU
                velocity_pred = None                # AST has no velocity head
                audio_inp = None
            else:
                audio_inp = data['audio'].float() / 32768.
                MAX_TIME = 5 * 60 * SAMPLE_RATE
                audio_inp_len = len(audio_inp)
                if audio_inp_len > MAX_TIME:
                    n_segments = 3 if audio_inp_len > 2 * MAX_TIME else 2
                    print('long audio, splitting to {} segments'.format(n_segments))
                    seg_len = audio_inp_len // n_segments
                    onsets_preds = []
                    offset_preds = []
                    frame_preds = []
                    vel_preds = []
                    for i_s in range(n_segments):
                        curr = audio_inp[i_s * seg_len: (i_s + 1) * seg_len].unsqueeze(0).cuda()
                        if _is_adapter:
                            curr_onset_pred, curr_offset_pred, _, curr_frame_pred, curr_velocity_pred = transcriber(curr)
                        else:
                            curr_mel = melspectrogram(curr.reshape(-1, curr.shape[-1])[:, :-1]).transpose(-1, -2)
                            curr_onset_pred, curr_offset_pred, _, curr_frame_pred, curr_velocity_pred = transcriber(curr_mel)
                        onsets_preds.append(curr_onset_pred)
                        offset_preds.append(curr_offset_pred)
                        frame_preds.append(curr_frame_pred)
                        vel_preds.append(curr_velocity_pred)
                    onset_pred = torch.cat(onsets_preds, dim=1)
                    offset_pred = torch.cat(offset_preds, dim=1)
                    frame_pred = torch.cat(frame_preds, dim=1)
                    velocity_pred = torch.cat(vel_preds, dim=1)
                else:
                    audio_inp = audio_inp.unsqueeze(0).cuda()
                    if _is_adapter:
                        _cqt = data.get('cqt')
                        _cqt_inp = _cqt.unsqueeze(0).cuda() if _cqt is not None else None
                        onset_pred, offset_pred, _, frame_pred, velocity_pred = transcriber(audio_inp, _cqt_inp)
                    else:
                        mel = melspectrogram(audio_inp.reshape(-1, audio_inp.shape[-1])[:, :-1]).transpose(-1, -2)
                        onset_pred, offset_pred, _, frame_pred, velocity_pred = transcriber(mel)
                print('done predicting.')
                onset_pred = onset_pred.detach().squeeze().cpu()
                frame_pred = frame_pred.detach().squeeze().cpu()
            # We assume onset predictions are of length N_KEYS * (len(instruments) + 1),
            # first N_KEYS classes are the first instrument, next N_KEYS classes are the next instrument, etc.,
            # and last N_KEYS classes are for pitch regardless of instrument
            # Currently, frame and offset predictions are only N_KEYS classes.
            onset_pred = onset_pred.detach().squeeze().cpu()
            frame_pred = frame_pred.detach().squeeze().cpu()

            peaks = get_peaks(onset_pred, 3) # we only want local peaks, in a 7-frame neighborhood, 3 to each side.
            onset_pred[~peaks] = 0

            unaligned_onsets = (data['unaligned_label'] == 3).float().numpy()
            unaligned_frames = (data['unaligned_label'] >= 2).float().numpy()

            onset_pred_np = onset_pred.numpy()
            frame_pred_np = frame_pred.numpy()

            # (bag-of-notes distance is computed AFTER note extraction below, so the
            #  adapter can count extracted note spikes instead of the dead >=0.5 product)

            # For adapter mode: build the sparse onset piano-roll for DTW by NATIVE-HEAD
            # decoding, not by thresholding the dense product pianoroll.
            #   - onset timing from the sharp onset gate sigma(onset), recovered as
            #       gate[t] = max_k onset_pred[t] / max_k frame_pred[t]   (== sigmoid(onset_logit),
            #       since onset_pred = sigma(onset)*pitchP and frame_pred = pitchP share argmax).
            #   - pitch from argmax of the frame (pitch) posterior — one pitch per frame
            #     (correct for monophonic singing).
            # onset_pred_np is already peak-picked above, so nonzero frames are product peaks;
            # keep only those whose recovered gate confidence clears the threshold -> one
            # clean, pitch-resolved onset per attack.
            if _is_adapter:
                onset_gate_thresh = 0.3     # ~GT note counts (gate runs below raw sigma(onset))
                eps = 1e-6
                onset_max = onset_pred_np[:, -N_KEYS:].max(axis=1)        # (T,) peak-picked product onset
                pitch_max = frame_pred_np[:, -N_KEYS:].max(axis=1)        # (T,) pitchP
                gate = np.clip(onset_max / (pitch_max + eps), 0.0, 1.0)   # ~ sigmoid(onset_logit)
                gate[onset_max < 0.02] = 0.0                              # drop numerically-unstable frames
                pitch_arg = frame_pred_np[:, -N_KEYS:].argmax(axis=1)     # predicted key (0..N_KEYS-1)
                base = onset_pred_np.shape[1] - N_KEYS                    # pitch-only block offset (0 for adapter)
                onset_pred_for_dtw = np.zeros_like(onset_pred_np)
                for t in range(len(gate)):
                    if gate[t] > onset_gate_thresh:
                        onset_pred_for_dtw[t, base + pitch_arg[t]] = gate[t]
                onset_pred_np_for_dtw = onset_pred_for_dtw
            else:
                onset_pred_np_for_dtw = onset_pred_np

            # Bag-of-notes distance (pitch only), computed AFTER note extraction. For the adapter
            # the product onset caps ~0.3, so count extracted onset spikes (one per note) rather
            # than thresholding the product at >=0.5 (which is always zero -> a dead metric).
            if _is_adapter:
                pred_bag_of_notes = (onset_pred_np_for_dtw[:, -N_KEYS:] > 0).sum(axis=0)
            else:
                pred_bag_of_notes = (onset_pred_np[:, -N_KEYS:] >= 0.5).sum(axis=0)
            gt_bag_of_notes = unaligned_onsets[:, -N_KEYS:].astype(bool).sum(axis=0)
            bon_dist = (((pred_bag_of_notes - gt_bag_of_notes) ** 2).sum()) ** 0.5
            bon_dist /= gt_bag_of_notes.sum()

            # --- DTW feature (chroma: octave-independent, time-compressed to super-frames) ---
            # Onset-only (default): align sharp onset chroma -> warps onset times; offsets are
            # not warped and fall back to global proportional scaling (t_off_src2 below).
            # Duration DTW (DURATION_DTW=1): also append the frame/sustain chroma so the warp
            # aligns note ends too, and offsets can be read off it (t_off_src1 below). The
            # sustain term is weighted by sustain_w relative to the onset term.
            duration_dtw = _is_adapter and os.environ.get('DURATION_DTW', '0') == '1'
            # Content-preserving mode (KEEP_MIDI_CONTENT=1): the DTW may only RE-TIME the
            # unaligned MIDI, never add/drop/merge notes. It disables the NEG drop and the
            # pseudo-label add below, and bumps colliding same-pitch onsets to the nearest
            # free frame instead of overwriting. Non-colliding clips are byte-identical to
            # the default path. Adapter-gated; default off keeps train.py behavior unchanged.
            keep_content = _is_adapter and os.environ.get('KEEP_MIDI_CONTENT', '0') == '1'
            onset_pred_comp = compress_time(compress_across_octave(onset_pred_np_for_dtw[:, -N_KEYS:]), DTW_FACTOR)
            onset_label_comp = compress_time(compress_across_octave(unaligned_onsets[:, -N_KEYS:]), DTW_FACTOR)
            if duration_dtw:
                sustain_w = float(os.environ.get('DURATION_DTW_W', '0.5'))   # sustain weight relative to onset
                frame_pred_bin = (frame_pred_np[:, -N_KEYS:] > 0.1).astype(np.uint8)
                frame_pred_comp = compress_time(compress_across_octave(frame_pred_bin), DTW_FACTOR)
                frame_label_comp = compress_time(compress_across_octave(unaligned_frames[:, -N_KEYS:]), DTW_FACTOR)
                n_pred = min(len(onset_pred_comp), len(frame_pred_comp))
                n_label = min(len(onset_label_comp), len(frame_label_comp))
                pred_feat = np.concatenate([onset_pred_comp[:n_pred], sustain_w * frame_pred_comp[:n_pred]], axis=1)
                label_feat = np.concatenate([onset_label_comp[:n_label], sustain_w * frame_label_comp[:n_label]], axis=1)
            else:
                pred_feat, label_feat = onset_pred_comp, onset_label_comp

            # Alignment experiments (adapter E-step only; all default off => byte-identical, train.py safe):
            #   LABEL_SMOOTH = Gaussian sigma (super-frames) blurring the DTW features -> softer cost.
            #   SOFT_DTW=1   = soft-DTW accumulation (SOFT_DTW_GAMMA temperature) instead of hard DTW.
            _lbl_smooth = float(os.environ.get('LABEL_SMOOTH', '0')) if _is_adapter else 0.0
            if _lbl_smooth > 0:
                pred_feat = gaussian_filter1d(pred_feat, _lbl_smooth, axis=0, mode='constant')
                label_feat = gaussian_filter1d(label_feat, _lbl_smooth, axis=0, mode='constant')
            if _is_adapter and os.environ.get('SOFT_DTW', '0') == '1':
                index1, index2 = _soft_dtw_path(pred_feat, label_feat,
                                                float(os.environ.get('SOFT_DTW_GAMMA', '1.0')))
                dtw_norm_dist = float('nan')   # softDTW: no normalizedDistance (viz-only field)
            else:
                alignment = dtw(pred_feat, label_feat, dist_method='euclidean')
                index1, index2 = alignment.index1, alignment.index2
                dtw_norm_dist = float(alignment.normalizedDistance)
            matches1, matches2 = get_matches(index1, index2), get_matches(index2, index1)

            aligned_onsets = np.zeros(onset_pred_np.shape, dtype=bool)
            aligned_frames = np.zeros(onset_pred_np.shape, dtype=bool)
            aligned_offsets = np.zeros(onset_pred_np.shape, dtype=bool)

            # We go over onsets (t, f) in the unaligned midi. For each onset, we find its approximate time based on DTW,
            # then find its precise time with likelihood local max
            for t, f in zip(*unaligned_onsets.nonzero()):
                t_comp = t // DTW_FACTOR
                t_src = matches2[t_comp]
                t_sources = list(range(DTW_FACTOR * min(t_src), DTW_FACTOR * max(t_src) + 1))
                # we extend the search area of local max to be ~0.5 second:
                t_sources_extended = get_margin(t_sources, len(aligned_onsets))
                # eliminate occupied positions. Allow only a single onset per 5 frames:
                existing_eliminated = [t_source for t_source in t_sources_extended if (aligned_onsets[t_source - 2: t_source + 3, f] == 0).all()]
                if len(existing_eliminated) > 0:
                    t_sources_extended = existing_eliminated

                t_src = max(t_sources_extended, key=lambda x: onset_pred_np[x, f]) # t_src is the most likely time in the local neighborhood for this note onset
                f_pitch = (len(self.instruments) * N_KEYS) + (f % N_KEYS)
                if keep_content:
                    # Preserve every unaligned note: never drop on NEG, and if the peak-picked
                    # frame is already taken by a same-pitch onset (all candidates were occupied),
                    # snap to the nearest free frame so the two notes stay distinct.
                    if aligned_onsets[t_src, f]:
                        t_src = _nearest_free_frame(aligned_onsets[:, f], t_src)
                elif onset_pred_np[t_src, f_pitch] < NEG: # filter negative according to pitch-only likelihood (can use f instead)
                    continue
                aligned_onsets[t_src, f] = 1 # set the label

                # Now we need to decide note duration and offset time. Find note length in unaligned midi:
                t_off = t
                while t_off < len(unaligned_frames) and unaligned_frames[t_off, f]:
                    t_off += 1
                note_len = t_off - t # this is the note length in the unaligned midi. We need note length in the audio.

                # option 2: use relative note length (global proportional scaling) — robust reference
                t_off_src2 = t_src + int(note_len * (len(aligned_onsets) / len(unaligned_onsets)))
                t_off_src2 = min(len(aligned_onsets), t_off_src2)

                # option 1: warp-mapped offset (duration DTW), GUARDED.
                # The warp can be distorted (weak onset/sustain signal). Unguarded, a failed lookup
                # fell back to the clip end (-> spurious full-length notes) and a distorted warp
                # inflated durations. Guards: on lookup failure OR a warp-mapped duration > 3x the
                # global-scaled duration, fall back to option 2 so a bad warp can't produce garbage.
                _dur2 = max(1, t_off_src2 - t_src)
                try:
                    t_off_src1 = max(matches2[(DTW_FACTOR * max(matches1[t_src // DTW_FACTOR]) + note_len) // DTW_FACTOR]) * DTW_FACTOR
                    t_off_src1 = max(t_src + 1, t_off_src1)
                    if (t_off_src1 - t_src) > 3 * _dur2:
                        t_off_src1 = t_off_src2
                except Exception:
                    t_off_src1 = t_off_src2

                # DURATION_DTW off -> use the global-scaled offset (t_off_src2).
                t_off_src = t_off_src1 if duration_dtw else t_off_src2
                aligned_frames[t_src: t_off_src, f] = 1

                if t_off_src < len(aligned_offsets):
                    aligned_offsets[t_off_src, f] = 1

            # eliminate instruments that do not exist in the unaligned midi
            inactive_instruments, active_instruments_list = get_inactive_instruments(unaligned_onsets, len(aligned_onsets))
            onset_pred_np[inactive_instruments] = 0

            pseudo_onsets = (onset_pred_np >= POS) & (~aligned_onsets)
            if keep_content:  # content-preserving: no net-new notes, only the re-timed MIDI onsets
                pseudo_onsets[:] = 0
            inst_only = len(self.instruments) * N_KEYS
            if first: # do not use pseudo labels for instruments in first labelling iteration since the model doesn't distinguish yet
                pseudo_onsets[:, : inst_only] = 0
            onset_label = np.maximum(pseudo_onsets, aligned_onsets)

            onsets_unknown = (onset_pred_np >= 0.5) & (~onset_label) # for mask
            if first: # do not use mask for instruments in first labelling iteration since the model doesn't distinguish yet between instruments
                onsets_unknown[:, : inst_only] = 0
            onset_mask = torch.from_numpy(~onsets_unknown).byte()
            # onset_mask = torch.ones(onset_label.shape).byte()

            pseudo_frames = np.zeros(pseudo_onsets.shape, dtype=pseudo_onsets.dtype)
            pseudo_offsets = np.zeros(pseudo_onsets.shape, dtype=pseudo_onsets.dtype)
            for t, f in zip(*onset_label.nonzero()):
                t_off = t
                while t_off < len(pseudo_frames) and frame_pred[t_off, f % N_KEYS] >= FRAME_POS:
                    t_off += 1
                pseudo_frames[t: t_off, f] = 1
                if t_off < len(pseudo_offsets):
                    pseudo_offsets[t_off, f] = 1
            frame_label = np.maximum(pseudo_frames, aligned_frames)
            offset_label = get_diff(frame_label, offset=True)

            frames_pitch_only = frame_label[:, -N_KEYS:]
            frames_unknown = (frame_pred_np >= 0.5) & (~frames_pitch_only)
            frame_mask = torch.from_numpy(~frames_unknown).byte()
            # frame_mask = torch.ones(frame_pred.shape).byte()

            label = np.maximum(2 * frame_label, offset_label)
            label = np.maximum(3 * onset_label, label).astype(np.uint8)

            if viz_dir is not None and flac in _viz_keys:
                try:
                    sid_str, seg_idx, seg_key = _parse_seg_key(flac)
                    gt_notes = _get_gt_notes_for_segment(_gt_data, sid_str, seg_idx)
                    fps = SAMPLE_RATE / HOP_LENGTH
                    pred_notes = []
                    pred_pitch = aligned_frames[:, -N_KEYS:]
                    for col in range(N_KEYS):
                        in_note, t_on = False, 0
                        for t, val in enumerate(pred_pitch[:, col]):
                            if val and not in_note:
                                t_on, in_note = t, True
                            elif not val and in_note:
                                pred_notes.append((t_on / fps, t / fps, col + MIN_MIDI))
                                in_note = False
                        if in_note:
                            pred_notes.append((t_on / fps, len(pred_pitch) / fps, col + MIN_MIDI))
                    # Model transcription: decode the MODEL's OWN notes (its onsets + frame-posterior
                    # durations) so the piano-roll shows GT vs pseudo-label vs what the model predicts.
                    model_notes = []
                    _m_on = onset_pred_np_for_dtw[:, -N_KEYS:] if _is_adapter else (onset_pred_np[:, -N_KEYS:] >= 0.5).astype(float)
                    _m_fr = frame_pred_np[:, -N_KEYS:]
                    for col in range(N_KEYS):
                        for t in np.where(_m_on[:, col] > 0)[0]:
                            t_off = t + 1
                            while t_off < len(_m_fr) and _m_fr[t_off, col] >= FRAME_POS:
                                t_off += 1
                            model_notes.append((t / fps, t_off / fps, col + MIN_MIDI))
                    if seg_key not in self._notes_history:
                        self._notes_history[seg_key] = {}
                    # --- RAW probability distributions (adapter): recompute native-head logits so
                    #     the histograms show the un-peak-picked signal. Resize to the canonical
                    #     length (onset_pred_np) so the time-series aligns with the aligned onsets.
                    gate_np = prod_np = offs_np = sus_np = None
                    probs = None
                    if _is_adapter:
                        try:
                            _dev = next(_inner.parameters()).device
                            _a = (data['audio'].float() / 32768.).unsqueeze(0).to(_dev)
                            _c = data.get('cqt')
                            _c = _c.unsqueeze(0).to(_dev) if _c is not None else None
                            with torch.no_grad():
                                _ol, _ofl, _octl, _clsl = _inner.forward_logits(_a, _c)
                                gate_np = torch.sigmoid(_ol)[0].cpu().numpy()
                                offs_np = torch.sigmoid(_ofl)[0].cpu().numpy()
                                _onpp, _frpp, _ofpp = _inner._per_pitch_probs(_ol[0], _ofl[0], _octl[0], _clsl[0])
                                prod_np = _onpp.max(dim=1).values.cpu().numpy()
                                sus_np = _frpp.max(dim=1).values.cpu().numpy()   # voicing / sustain proxy
                                nopitch_np = torch.softmax(_octl, -1)[0, :, 4].cpu().numpy()
                            _T = onset_pred_np.shape[0]
                            if len(gate_np) != _T:   # batched pad -> resize to canonical length
                                _xs = np.linspace(0, 1, len(gate_np)); _xt = np.linspace(0, 1, _T)
                                gate_np = np.interp(_xt, _xs, gate_np)
                                prod_np = np.interp(_xt, _xs, prod_np)
                                offs_np = np.interp(_xt, _xs, offs_np)
                                sus_np = np.interp(_xt, _xs, sus_np)
                                nopitch_np = np.interp(_xt, _xs, nopitch_np)
                            def _pstat(x, thr):
                                return {'max': float(x.max()), 'p99': float(np.percentile(x, 99)),
                                        'p50': float(np.percentile(x, 50)), 'mean': float(x.mean()),
                                        f'frac_gt_{thr}': float((x > thr).mean())}
                            probs = {
                                'onset_gate': _pstat(gate_np, 0.3),
                                'onset_prod': _pstat(prod_np, 0.05),
                                'offset':     _pstat(offs_np, 0.5),
                                'pitch': {'nopitch_mean': float(nopitch_np.mean())},
                                'thresholds': {'onset_gate': 0.3, 'onset_prod': 0.05, 'offset': 0.5},
                            }
                        except Exception as _pe:
                            print(f'Warning: probs viz failed for {flac}: {_pe}')
                            gate_np = prod_np = offs_np = sus_np = None

                    self._notes_history[seg_key][viz_tag] = {
                        'pred': pred_notes,
                        'model': model_notes,
                        'gt': [(o, f, m) for o, f, m in gt_notes],
                        'dtw': {
                            'bon_dist': float(bon_dist),
                            'dtw_normalized_distance': dtw_norm_dist,
                            'dtw_pred_frames': int(onset_pred_comp.shape[0]),
                            'dtw_label_frames': int(onset_label_comp.shape[0]),
                            'n_pred_events': int((onset_pred_np[:, -N_KEYS:] > 0).any(axis=1).sum()),
                            'n_label_events': int(unaligned_onsets[:, -N_KEYS:].any(axis=1).sum()),
                            'n_aligned_onsets': int(aligned_onsets[:, -N_KEYS:].sum()),
                        },
                        'probs': probs,
                    }
                    _visualize_notes(viz_dir, seg_key, self._notes_history[seg_key])
                    _aligned_onset_t = np.where(aligned_onsets[:, -N_KEYS:].any(axis=1))[0]
                    _visualize_diag(
                        viz_dir, seg_key,
                        onset_pred_np[:, -N_KEYS:],
                        aligned_onsets[:, -N_KEYS:],
                        viz_tag, bon_dist=bon_dist,
                        pred_raw=onset_pred_comp,
                        pred_smooth=None,
                        label_raw=onset_label_comp,
                        label_smooth=None,
                        gate=gate_np, prod=prod_np, offset=offs_np,
                        aligned_onset_t=(_aligned_onset_t if gate_np is not None else None),
                        sus=sus_np,
                        # Viz only: continuous frame-prob heatmap (pre-binarize). The DTW warp
                        # still consumes the >0.1 binarized feature built at frame_pred_comp above;
                        # this float-preserving path feeds the plot ONLY and never the warp.
                        sus_pred_chroma=compress_time(compress_across_octave_float(
                            frame_pred_np[:, -N_KEYS:].astype(np.float32)), DTW_FACTOR),
                        sus_gt_chroma=compress_time(compress_across_octave(
                            unaligned_frames[:, -N_KEYS:]), DTW_FACTOR),
                        aligned_offset_t=np.where(aligned_offsets[:, -N_KEYS:].any(axis=1))[0],
                        unaligned_onsets_pitch=unaligned_onsets[:, -N_KEYS:],
                    )
                    if notes_json_path is not None:
                        try:
                            with open(notes_json_path, 'w') as jf:
                                json.dump(self._notes_history, jf)
                        except Exception as e:
                            print(f'Warning: could not write notes JSON: {e}')
                except Exception as e:
                    print(f'Warning: viz failed for {flac}: {e}')

            if to_save is not None:
                save_midi_alignments_and_predictions(to_save, data['path'], self.instruments,
                                         aligned_onsets, aligned_frames,
                                         onset_pred_np, frame_pred_np, prefix='')
                # time_now = datetime.now().strftime('%y%m%d-%H%M%S')
                # frames2midi(to_save + '/' + data['path'].replace('.flac', '').split('/')[-1] + '_alignment_' + time_now + '.mid',
                #             aligned_onsets[:, : inst_only], aligned_frames[:, : inst_only],
                #             64. * aligned_onsets[:, : inst_only],
                #             inst_mapping=self.instruments)
                # frames2midi_pitch(to_save + '/' + data['path'].replace('.flac', '').split('/')[-1] + '_alignment_pitch_' + time_now + '.mid',
                #                 aligned_onsets[:, -N_KEYS:], aligned_frames[:, -N_KEYS:],
                #                 64. * aligned_onsets[:, -N_KEYS:])
                # predicted_onsets = onset_pred_np >= 0.5
                # predicted_frames = frame_pred_np >= 0.5
                # frames2midi(to_save + '/' + data['path'].replace('.flac', '').split('/')[-1] + '_pred_' + time_now + '.mid',
                #             predicted_onsets[:, : inst_only], predicted_frames[:, : inst_only],
                #             64. * predicted_onsets[:, : inst_only],
                #             inst_mapping=self.instruments)
                # frames2midi_pitch(to_save + '/' + data['path'].replace('.flac', '').split('/')[-1] + '_pred_pitch_' + time_now + '.mid',
                #             predicted_onsets[:, -N_KEYS:], predicted_frames[:, -N_KEYS:],
                #             64. * predicted_onsets[:, -N_KEYS:])
                # if len(self.instruments) > 1:
                #     max_pred_onsets = max_inst(onset_pred_np)
                #     frames2midi(to_save + '/' + data['path'].replace('.flac', '').split('/')[-1] + '_pred_max_' + time_now + '.mid',
                #                 max_pred_onsets[:, : inst_only], predicted_frames[:, : inst_only],
                #                 64. * max_pred_onsets[:, : inst_only],
                #                 inst_mapping=self.instruments)
            if update:
                if not BEST_BON or bon_dist < data.get('BON', float('inf')):
                    data['label'] = torch.from_numpy(label).byte()
                    data['onset_mask'] = onset_mask
                    data['frame_mask'] = frame_mask
                if bon_dist < data.get('BON', float('inf')):
                    print('Bag of notes distance improved from {} to {}'.format(data.get('BON', float('inf')), bon_dist))
                    data['BON'] = bon_dist

                    if to_save is not None:
                        os.makedirs(to_save + '/BEST_BON', exist_ok=True)
                        save_midi_alignments_and_predictions(to_save + '/BEST_BON', data['path'], self.instruments,
                                                             aligned_onsets, aligned_frames,
                                                             onset_pred_np, frame_pred_np, prefix='BEST_BON')

            if velocity_pred is not None:
                velocity_pred = velocity_pred.detach().squeeze().cpu()
            else:
                velocity_pred = torch.zeros(frame_pred.shape, dtype=torch.float32)
            # velocity_pred = torch.from_numpy(new_vels)
            velocity_pred = (128. * velocity_pred)
            velocity_pred[velocity_pred < 0.] = 0.
            velocity_pred[velocity_pred > 127.] = 127.
            velocity_pred = velocity_pred.byte()
            if update:
                data['velocity'] = velocity_pred

            if audio_inp is not None:
                del audio_inp
            try:
                del mel
            except:
                pass
            del onset_pred
            try:
                del offset_pred
            except:
                pass
            del frame_pred
            del velocity_pred
            torch.cuda.empty_cache()

        # Restore the train/eval mode the model had on entry (see eval() above).
        if _restore_train:
            _inner.train()
