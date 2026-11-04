"""E-step-only harness.

Runs ONLY the EM E-step (dataset.update_pts -> transcriber inference + DTW
alignment) once, with no M-step, no optimizer, and no training loop. Use it to
iterate on the DTW alignment (onsets_and_frames/dataset.py:update_pts) without
paying for a full training run.

It deliberately mirrors train.py's setup (seed pinning, adapter-knob env bridge,
EMDATASET build, transcriber load) so the E-step sees exactly the same inputs it
would during real training. The ONLY thing dropped is the M-step.

Examples:
    python train_estep_only.py with adapter_mode=True max_groups=5
    python train_estep_only.py with adapter_mode=True DURATION_DTW=1 DURATION_DTW_W=0.5
    python train_estep_only.py with adapter_mode=True update=False   # don't mutate in-mem labels

Notes:
  * The .pt cache in <data>_NoteEM_tsv already holds audio+CQT+unaligned_label,
    so dataset build skips the librosa CQT recompute. It does NOT cache the
    transcriber predictions, so every run still re-does the GPU inference sweep
    over the #0 clips. For a single run / param sweep that is fine and fast.
  * update_pts only mutates self.pts in memory (+ writes MIDI/viz under logdir).
    It never writes back to the shared .pt tsv cache, so this harness cannot
    corrupt the labels train.py reads. `update=False` additionally skips the
    in-memory label mutation for pure read-only experiments.
"""
import os
import json
import random
from datetime import datetime
import numpy as np
from scipy.ndimage import gaussian_filter1d
from sacred import Experiment
from sacred.commands import print_config
from sacred.observers import FileStorageObserver
from torch.utils.data import DataLoader
from onsets_and_frames import *
from onsets_and_frames.dataset import (
    EMDATASET, compress_time, compress_across_octave, get_matches, get_margin,
    get_diff, _nearest_free_frame, _soft_dtw_path, _visualize_diag, _visualize_notes,
    _parse_seg_key, DTW_FACTOR,
)
from dtw import dtw
from torch.nn import DataParallel
from onsets_and_frames.transcriber import load_weights


def set_diff(model, diff=True):
    for p in model.parameters():
        p.requires_grad = diff


def _feedback_align_clip(unaligned_label, prev_label, keep_content, POS=1.1, NEG=-0.1, FRAME_POS=0.5,
                         w_onset=1.0, w_frame=0.0, w_offset=0.0,
                         soft_dtw=False, soft_dtw_gamma=1.0, label_smooth=0.0):
    """One feedback E-step for a single clip (Option B — harness-local, no model inference).

    Aligns the unaligned MIDI to the PREVIOUS epoch's pseudo-label (prev_label), content-preserving,
    mirroring onsets_and_frames.dataset.update_pts but with prev_label as the DTW target.

    Multi-channel DTW feature (independent, weighted channels — NOT a single 3/2/1 ordinal code):
        feat = concat([ w_onset·onset_chroma, w_frame·frame_chroma, w_offset·offset_chroma ])
    The frame/offset channels are only appended when their weight > 0, so with w_frame=0 and
    w_offset=0 the feature is EXACTLY w_onset·onset_chroma — i.e. onset-only. With the default
    w_onset=1.0 that is byte-identical to the previous onset-only feedback DTW (scaling a single
    channel by a constant cannot change the DTW path anyway). Separate channels keep onset/frame/
    offset orthogonal under euclidean distance, so onset contrast is preserved (unlike a 3/2/1
    single axis where sustain=2 would swamp the onset=3 spikes).

    Returns (label, aligned_onsets, aligned_frames, onset_pred_np, onset_chroma_pred, onset_chroma_label).
    """
    unaligned_onsets = (unaligned_label == 3).float().numpy()   # (T, C) source MIDI onsets
    unaligned_frames = (unaligned_label >= 2).float().numpy()
    unaligned_offs   = (unaligned_label == 1).float().numpy()   # MIDI offset markers
    onset_pred_np = (prev_label == 3).numpy().astype(np.float32)  # (T, C) target onsets ({0,1})
    frame_pred = (prev_label >= 2).numpy().astype(np.float32)     # (T, C) target frames ({0,1})
    offs_pred  = (prev_label == 1).numpy().astype(np.float32)     # (T, C) target offsets ({0,1})

    def _chroma(x):
        return compress_time(compress_across_octave(x[:, -N_KEYS:]), DTW_FACTOR)

    # onset chroma is always returned (for the viz) and is the first DTW channel.
    onset_chroma_pred  = _chroma(onset_pred_np)
    onset_chroma_label = _chroma(unaligned_onsets)
    pred_chans  = [w_onset * onset_chroma_pred]
    label_chans = [w_onset * onset_chroma_label]
    if w_frame > 0:
        pred_chans.append(w_frame * _chroma(frame_pred))
        label_chans.append(w_frame * _chroma(unaligned_frames))
    if w_offset > 0:
        pred_chans.append(w_offset * _chroma(offs_pred))
        label_chans.append(w_offset * _chroma(unaligned_offs))
    # all channels on one side share the same compressed length (same source T); guard anyway.
    _np = min(len(c) for c in pred_chans); _nl = min(len(c) for c in label_chans)
    pred_feat  = np.concatenate([c[:_np] for c in pred_chans], axis=1)
    label_feat = np.concatenate([c[:_nl] for c in label_chans], axis=1)
    # Kept for callers/parity with update_pts naming.
    onset_pred_comp, onset_label_comp = onset_chroma_pred, onset_chroma_label

    # Label smoothing (experiment): blur the DTW features along time so onset spikes become soft
    # bumps -> smoother cost landscape, more tolerant alignment (partially restores the graded
    # signal the binary feedback target lost). label_smooth = Gaussian sigma in super-frames; 0 = off.
    if label_smooth > 0:
        pred_feat = gaussian_filter1d(pred_feat, label_smooth, axis=0, mode='constant')
        label_feat = gaussian_filter1d(label_feat, label_smooth, axis=0, mode='constant')

    # softDTW (experiment) vs hard DTW. With soft_dtw=False AND label_smooth=0 this is the exact
    # dtw(...) call as before -> byte-identical baseline.
    if soft_dtw:
        index1, index2 = _soft_dtw_path(pred_feat, label_feat, soft_dtw_gamma)
    else:
        alignment = dtw(pred_feat, label_feat, dist_method='euclidean')
        index1, index2 = alignment.index1, alignment.index2
    matches1 = get_matches(index1, index2)   # noqa: F841 (parity with update_pts)
    matches2 = get_matches(index2, index1)

    aligned_onsets = np.zeros(onset_pred_np.shape, dtype=bool)
    aligned_frames = np.zeros(onset_pred_np.shape, dtype=bool)
    aligned_offsets = np.zeros(onset_pred_np.shape, dtype=bool)

    for t, f in zip(*unaligned_onsets.nonzero()):
        t_comp = t // DTW_FACTOR
        t_src = matches2[t_comp]
        t_sources = list(range(DTW_FACTOR * min(t_src), DTW_FACTOR * max(t_src) + 1))
        t_sources_extended = get_margin(t_sources, len(aligned_onsets))
        existing_eliminated = [ts for ts in t_sources_extended
                               if (aligned_onsets[ts - 2: ts + 3, f] == 0).all()]
        if len(existing_eliminated) > 0:
            t_sources_extended = existing_eliminated
        t_src = max(t_sources_extended, key=lambda x: onset_pred_np[x, f])
        if keep_content:
            if aligned_onsets[t_src, f]:
                t_src = _nearest_free_frame(aligned_onsets[:, f], t_src)
        elif onset_pred_np[t_src, f] < NEG:
            continue
        aligned_onsets[t_src, f] = 1
        # duration from the MIDI note length, globally scaled (DURATION_DTW off for feedback)
        t_off = t
        while t_off < len(unaligned_frames) and unaligned_frames[t_off, f]:
            t_off += 1
        note_len = t_off - t
        t_off_src = t_src + int(note_len * (len(aligned_onsets) / len(unaligned_onsets)))
        t_off_src = min(len(aligned_onsets), t_off_src)
        aligned_frames[t_src: t_off_src, f] = 1
        if t_off_src < len(aligned_offsets):
            aligned_offsets[t_off_src, f] = 1

    # label build (content-preserving: no pseudo-adds; prev-frame-driven duration extension)
    pseudo_onsets = (onset_pred_np >= POS) & (~aligned_onsets)
    if keep_content:
        pseudo_onsets[:] = 0
    onset_label = np.maximum(pseudo_onsets, aligned_onsets)

    pseudo_frames = np.zeros(pseudo_onsets.shape, dtype=pseudo_onsets.dtype)
    for t, f in zip(*onset_label.nonzero()):
        t_off = t
        while t_off < len(pseudo_frames) and frame_pred[t_off, f % N_KEYS] >= FRAME_POS:
            t_off += 1
        pseudo_frames[t: t_off, f] = 1
    frame_label = np.maximum(pseudo_frames, aligned_frames)
    offset_label = get_diff(frame_label, offset=True)

    label = np.maximum(2 * frame_label, offset_label)
    label = np.maximum(3 * onset_label, label).astype(np.uint8)
    return label, aligned_onsets, aligned_frames, onset_pred_np, onset_pred_comp, onset_label_comp


def _notes_from_frames(pred_pitch, fps):
    """Extract (onset_s, offset_s, midi) notes from a (T, N_KEYS) binary frame roll.
    Same bar-extraction update_pts uses for the _visualize_notes piano-roll."""
    notes = []
    for col in range(pred_pitch.shape[1]):
        in_note, t_on = False, 0
        for t, val in enumerate(pred_pitch[:, col]):
            if val and not in_note:
                t_on, in_note = t, True
            elif not val and in_note:
                notes.append((t_on / fps, t / fps, col + MIN_MIDI))
                in_note = False
        if in_note:
            notes.append((t_on / fps, len(pred_pitch) / fps, col + MIN_MIDI))
    return notes


def _label_to_notes(label_np, fps):
    """Extract onset-anchored notes [[on_s, off_s, midi], ...] from a (T, C) pseudo-label
    (3=onset, 2=frame, 1=offset). ONE note per onset (preserves note count); the offset is the
    end of the contiguous frame span after the onset, capped at the next same-pitch onset.
    midi = pitch-column index + MIN_MIDI. Used to serialize each epoch's labels for evaluation."""
    pitch = label_np[:, -N_KEYS:]
    onsets = (pitch == 3)
    frames = (pitch >= 2)
    T = pitch.shape[0]
    notes = []
    for f in range(N_KEYS):
        on_ts = np.where(onsets[:, f])[0]
        for i, t in enumerate(on_ts):
            nxt = on_ts[i + 1] if i + 1 < len(on_ts) else T
            t_off = t + 1
            while t_off < nxt and t_off < T and frames[t_off, f]:
                t_off += 1
            notes.append([round(float(t) / fps, 6), round(float(t_off) / fps, 6), int(f + MIN_MIDI)])
    notes.sort()
    return notes


def _collect_epoch_labels(dataset, fps):
    """{seg_key: [[on_s, off_s, midi], ...]} of the current pseudo-labels for every #0 clip."""
    out = {}
    for flac, data in dataset.pts.items():
        if 'label' not in data or 'unaligned_label' not in data:
            continue
        _, _, seg_key = _parse_seg_key(flac)
        out[seg_key] = _label_to_notes(data['label'].numpy(), fps)
    return out


def _feedback_estep(dataset, viz_dir, viz_keys, viz_tag, keep_content, POS, NEG, dtw_w=(1.0, 0.0, 0.0),
                    soft_dtw=False, soft_dtw_gamma=1.0, label_smooth=0.0):
    """Run one feedback E-step over all clips: re-align each MIDI to its previous pseudo-label
    (data['label']) and overwrite data['label'] with the result (chains to the next epoch).
    dtw_w = (w_onset, w_frame, w_offset) selects the multi-channel DTW feature (defaults onset-only);
    soft_dtw/soft_dtw_gamma pick softDTW over hard DTW; label_smooth blurs the DTW features.
    For the viz clips, renders the shared diag viz AND appends this epoch to the per-clip
    _notes_history so {seg_key}.png gets one stacked piano-roll panel per epoch."""
    _viz_set = set(viz_keys) if viz_keys is not None else set()
    fps = SAMPLE_RATE / HOP_LENGTH
    _w_on, _w_fr, _w_off = dtw_w
    n = 0
    for flac, data in dataset.pts.items():
        if 'label' not in data or 'unaligned_label' not in data:
            continue
        n += 1
        label, aligned_onsets, aligned_frames, onset_pred_np, onset_pred_comp, onset_label_comp = \
            _feedback_align_clip(data['unaligned_label'], data['label'], keep_content, POS, NEG,
                                 w_onset=_w_on, w_frame=_w_fr, w_offset=_w_off,
                                 soft_dtw=soft_dtw, soft_dtw_gamma=soft_dtw_gamma, label_smooth=label_smooth)
        if viz_dir is not None and flac in _viz_set:
            try:
                unaligned_onsets = (data['unaligned_label'] == 3).float().numpy()
                _, _, seg_key = _parse_seg_key(flac)
                _visualize_diag(
                    viz_dir, seg_key,
                    onset_pred_np[:, -N_KEYS:],       # heatmap = previous pseudo-label onsets (target)
                    aligned_onsets[:, -N_KEYS:],
                    viz_tag, bon_dist=None,
                    pred_raw=onset_pred_comp, label_raw=onset_label_comp,
                    unaligned_onsets_pitch=unaligned_onsets[:, -N_KEYS:],
                )
                # Append this epoch to the piano-roll history (GT reused from epoch 1) so
                # {seg_key}.png shows one row per epoch -> see if the alignment moves/improves.
                hist = dataset._notes_history.setdefault(seg_key, {})
                gt = next((e['gt'] for e in hist.values() if 'gt' in e), [])
                hist[viz_tag] = {
                    'pred': _notes_from_frames(aligned_frames[:, -N_KEYS:], fps),
                    'gt': gt,
                    'dtw': {},
                }
                _visualize_notes(viz_dir, seg_key, hist)
            except Exception as e:
                print(f'Warning: feedback viz failed for {flac}: {e}')
        data['label'] = torch.from_numpy(label).byte()   # chain forward
    print(f'[feedback] re-aligned {n} clips to the previous pseudo-label ({viz_tag})')


def _verify_content(dataset, viz_tag):
    """Per-epoch content check (text only): compare each clip's aligned onsets (data['label']==3)
    to the unaligned MIDI per pitch. Any per-pitch count mismatch means a note was added, dropped,
    or merged this epoch. Pitch itself can never change (each onset is placed in its source column),
    so count equality per pitch == 'same notes, only timestamps moved'."""
    print(f'\n[verify] ({viz_tag}) checking the E-step preserved note content (count per pitch)...')
    n_clips = n_bad = 0
    total_un = total_al = 0
    worst = []
    for flac, data in dataset.pts.items():
        if 'label' not in data or 'unaligned_label' not in data:
            continue
        n_clips += 1
        un = (data['unaligned_label'] == 3).numpy().astype(np.int64).sum(axis=0)
        al = (data['label'] == 3).numpy().astype(np.int64).sum(axis=0)
        total_un += int(un.sum()); total_al += int(al.sum())
        if not np.array_equal(un, al):
            n_bad += 1
            added = int(np.clip(al - un, 0, None).sum())
            dropped = int(np.clip(un - al, 0, None).sum())
            worst.append((added + dropped, os.path.basename(flac), added, dropped))
    print(f'[verify] ({viz_tag}) clips checked: {n_clips} | note-preserving: {n_clips - n_bad} | '
          f'changed: {n_bad}')
    print(f'[verify] ({viz_tag}) total onsets  unaligned={total_un}  aligned={total_al}  '
          f'(delta={total_al - total_un:+d})')
    if n_bad:
        worst.sort(reverse=True)
        print(f'[verify] ({viz_tag}) clips where content changed (worst first):')
        for _d, name, added, dropped in worst[:20]:
            print(f'    {name}: +{added} added  -{dropped} dropped/merged')
    else:
        print(f'[verify] ({viz_tag}) => OK: every note preserved with its pitch; only timestamps changed.')


def _onset_notes_frames(label_np):
    """{pitch_col: [(onset_frame, offset_frame), ...]} — onset-anchored note spans from a label
    (3=onset, 2/3=frame). Works on both data['label'] and data['unaligned_label']."""
    pitch = label_np[:, -N_KEYS:]
    onsets = (pitch == 3)
    frames = (pitch >= 2)
    T = pitch.shape[0]
    out = {}
    for f in range(N_KEYS):
        on_ts = np.where(onsets[:, f])[0]
        lst = []
        for i, t in enumerate(on_ts):
            nxt = on_ts[i + 1] if i + 1 < len(on_ts) else T
            t_off = t + 1
            while t_off < nxt and t_off < T and frames[t_off, f]:
                t_off += 1
            lst.append((int(t), int(t_off)))
        out[f] = lst
    return out


def _offset_source_report(dataset, viz_tag, fps):
    """Which stage set each note's OFFSET? Post-hoc over the saved labels (covers every epoch).

    The offset of each note is the END of the UNION of two spans:
      Stage 1 (MIDI duration): onset + MIDI note length  (global scale is 1 here: same clip length)
      Stage 2 (frame extension): extend while the prediction's frame posterior stays voiced
    The actual offset = max of the two. Pairing aligned<->MIDI notes per pitch (order-preserving;
    content is preserved so counts match), a note is 'frame-extension governed' when its aligned
    duration exceeds the MIDI note length (Stage 2 won), else 'MIDI-duration governed' (Stage 1)."""
    n_notes = n_ext = 0
    infl = []
    for flac, data in dataset.pts.items():
        if 'label' not in data or 'unaligned_label' not in data:
            continue
        al = _onset_notes_frames(data['label'].numpy())
        mi = _onset_notes_frames(data['unaligned_label'].numpy())
        for f in range(N_KEYS):
            for (ao, af), (mo, mf) in zip(al.get(f, []), mi.get(f, [])):
                n_notes += 1
                d = (af - ao) - (mf - mo)        # aligned_len - midi_len, in frames
                infl.append(d)
                if d > 1:                        # >~32 ms longer than the MIDI note => frames extended it
                    n_ext += 1
    if n_notes == 0:
        print(f'[offset-src] ({viz_tag}) no notes to analyze')
        return
    mean_infl_ms = 1000.0 * float(np.mean(infl)) / fps
    print(f'[offset-src] ({viz_tag}) notes={n_notes} | '
          f'MIDI-duration governed={100 * (n_notes - n_ext) / n_notes:.1f}% | '
          f'frame-extension governed={100 * n_ext / n_notes:.1f}% | '
          f'mean(aligned-MIDI) duration={mean_infl_ms:+.1f} ms')


ex = Experiment('estep_only')


@ex.config
def config():
    adapter_mode = False  # Set True to use EffNetb0 (AST) as the EM backbone instead of OnsetsAndFrames
    logdir = 'runs/transcriber-estep_only-' + datetime.now().strftime('%y%m%d-%H%M%S') + f'-adapter_{adapter_mode}'
    transcriber_ckpt = '/data/hakka/singing_transcription_ICASSP2021/AST/models/1005_e_4' if adapter_mode else 'ckpts/model_64.pt'
    multi_ckpt = False  # Flag if the ckpt was trained on pitch only or instrument-sensitive.
    visualize = True    # save piano-roll PNGs and notes_log.json for the E-step
    gt_json_path = '/data/hakka/singing_transcription_ICASSP2021/MIR-ST500_20210206/MIR-ST500_corrected.json'
    max_groups = None   # limit # of groups (None = all); set small (e.g. 5) for fast DTW iteration
    only_groups = None  # explicit list of group names to run (e.g. ['mirst_416_seg14']); overrides max_groups. Targets specific clips for viz/debug.
    random_seed = 42    # pin all RNGs so A/B runs differ only by the intended change

    # E-step behaviour knobs (passed straight to update_pts).
    update = True       # True: mutate in-mem labels (like train.py); False: pure read-only alignment
    verify_content = True  # after the E-step, assert DTW only re-timed notes (no add/drop/merge). Needs update=True.
    epochs = 5          # iterate the E-step (no M-step). Epoch 1 aligns MIDI to the MODEL prediction;
                        # epochs>=2 re-align MIDI to the PREVIOUS epoch's pseudo-label (feedback loop).
                        # With a fixed model this converges at epoch 1 — the per-epoch viz shows that.
    save_labels_json = True  # dump each epoch's pseudo-label notes to logdir/estep_labels.json (for test_estep_only.py)
    first = True        # first labelling pass (this harness runs a single pass)
    best_bon = False    # only keep alignment if bag-of-notes distance improved (train.py uses this epoch>1)
    POS = 1.1           # pseudo-label positive threshold (>1 => no pseudo label), matches train.py
    NEG = -0.1          # pseudo-label negative threshold (<0 => no pseudo label), matches train.py

    # Adapter EM-loop knobs — identical to train.py so the DTW sees the same config.
    ONSET_ONLY     = int(os.environ.get('ONSET_ONLY', 0))
    USE_FOCAL      = int(os.environ.get('USE_FOCAL', 0))
    POS_WEIGHT     = float(os.environ.get('POS_WEIGHT', 20))
    FOCAL_ALPHA    = float(os.environ.get('FOCAL_ALPHA', 0.4))
    DURATION_DTW   = int(os.environ.get('DURATION_DTW', 0))        # RETIRED in this harness: neutralized to onset-only
                                                                   # (setting it to 1 changes nothing). Use DTW_W_* below.
    DURATION_DTW_W = float(os.environ.get('DURATION_DTW_W', 0.5))  # (unused; kept for config compatibility)
    KEEP_MIDI_CONTENT = int(os.environ.get('KEEP_MIDI_CONTENT', 0))  # 1 = DTW may only re-time notes; never add/drop/merge (adapter only)

    # Multi-channel DTW feature weights (feedback epochs >=2). The DTW feature is
    #   concat([ DTW_W_ONSET·onset, DTW_W_FRAME·frame, DTW_W_OFFSET·offset ])  (independent channels).
    # DTW_W_FRAME=0 and DTW_W_OFFSET=0 => onset-only, byte-identical to the baseline (the default).
    # To align note ends too, set e.g. DTW_W_FRAME=0.5 (and/or DTW_W_OFFSET=0.3).
    DTW_W_ONSET  = float(os.environ.get('DTW_W_ONSET', 1.0))
    DTW_W_FRAME  = float(os.environ.get('DTW_W_FRAME', 0.0))
    DTW_W_OFFSET = float(os.environ.get('DTW_W_OFFSET', 0.0))

    # Alignment-algorithm experiments (feedback epochs >=2 only; default off = baseline hard DTW):
    SOFT_DTW       = int(os.environ.get('SOFT_DTW', 0))          # 1 = softDTW instead of hard DTW
    SOFT_DTW_GAMMA = float(os.environ.get('SOFT_DTW_GAMMA', 1.0))  # softDTW temperature (->0 = hard DTW)
    LABEL_SMOOTH   = float(os.environ.get('LABEL_SMOOTH', 0.0))  # Gaussian sigma (super-frames) to blur DTW feats; 0 = off
    pred_cache     = os.environ.get('ESTEP_PRED_CACHE', '')      # path to cache epoch-1 predictions (replay across runs); '' = off

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    sequence_length = SEQ_LEN

    ex.observers.append(FileStorageObserver.create(logdir))


@ex.automain
def estep_only(logdir, device, sequence_length, transcriber_ckpt, multi_ckpt, adapter_mode,
               visualize, gt_json_path, max_groups, only_groups, random_seed,
               update, verify_content, epochs, save_labels_json, first, best_bon, POS, NEG,
               ONSET_ONLY, USE_FOCAL, POS_WEIGHT, FOCAL_ALPHA, DURATION_DTW, DURATION_DTW_W,
               KEEP_MIDI_CONTENT, DTW_W_ONSET, DTW_W_FRAME, DTW_W_OFFSET,
               SOFT_DTW, SOFT_DTW_GAMMA, LABEL_SMOOTH, pred_cache):

    print_config(ex.current_run)
    os.makedirs(logdir, exist_ok=True)

    # Pin every RNG exactly as train.py does (dataset data-order, dropout). There is no
    # DataLoader / M-step here, but EMDATASET still random.shuffles at load time.
    random.seed(random_seed)
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)
    torch.cuda.manual_seed_all(random_seed)
    print(f'[seed] pinned RNGs to {random_seed}')

    # Bridge the adapter knobs to the env vars the E-step (dataset.update_pts) reads internally.
    os.environ['ONSET_ONLY']     = str(ONSET_ONLY)
    os.environ['USE_FOCAL']      = str(USE_FOCAL)
    os.environ['POS_WEIGHT']     = str(POS_WEIGHT)
    os.environ['FOCAL_ALPHA']    = str(FOCAL_ALPHA)
    # These env vars are read by epoch-1 dataset.update_pts (and the feedback epochs). All default
    # to their no-op values, so train.py (which never sets the alignment-experiment vars) is unaffected.
    os.environ['DURATION_DTW']   = str(DURATION_DTW)     # 1 = onset+frame DTW feature (epoch 1)
    os.environ['DURATION_DTW_W'] = str(DURATION_DTW_W)
    os.environ['KEEP_MIDI_CONTENT'] = str(KEEP_MIDI_CONTENT)
    os.environ['SOFT_DTW']       = str(SOFT_DTW)         # 1 = softDTW alignment (epoch 1 + feedback)
    os.environ['SOFT_DTW_GAMMA'] = str(SOFT_DTW_GAMMA)
    os.environ['LABEL_SMOOTH']   = str(LABEL_SMOOTH)     # Gaussian sigma blurring DTW feats
    if pred_cache:
        os.environ['ESTEP_PRED_CACHE'] = pred_cache      # reuse epoch-1 predictions across alignment runs
    dtw_w = (DTW_W_ONSET, DTW_W_FRAME, DTW_W_OFFSET)   # multi-channel DTW feature weights (feedback)
    print(f'[adapter knobs] ONSET_ONLY={ONSET_ONLY} USE_FOCAL={USE_FOCAL} POS_WEIGHT={POS_WEIGHT} '
          f'FOCAL_ALPHA={FOCAL_ALPHA} KEEP_MIDI_CONTENT={KEEP_MIDI_CONTENT} '
          f'DTW_W=(onset={DTW_W_ONSET}, frame={DTW_W_FRAME}, offset={DTW_W_OFFSET})')
    print(f'[align knobs] DURATION_DTW={DURATION_DTW} SOFT_DTW={SOFT_DTW} SOFT_DTW_GAMMA={SOFT_DTW_GAMMA} '
          f'LABEL_SMOOTH={LABEL_SMOOTH} pred_cache={"on" if pred_cache else "off"} '
          f'(these apply to epoch 1 via dataset.update_pts AND feedback epochs)')

    data_name = 'mirst500_15sec_data_full_zeroshot'
    train_data_path = f'/data/hakka/mynoteem_new/data/{data_name}_NoteEM_audio'
    labels_path = f'/data/hakka/mynoteem_new/data/{data_name}_NoteEM_tsv'
    os.makedirs(labels_path, exist_ok=True)

    train_groups = sorted([g for g in os.listdir(labels_path) if os.path.isdir(os.path.join(labels_path, g))])
    if only_groups:
        _want = set(only_groups)
        train_groups = [g for g in train_groups if g in _want]
        _missing = _want - set(train_groups)
        if _missing:
            print(f'[only_groups] WARNING: not found: {sorted(_missing)}')
        print(f'[only_groups] running {len(train_groups)} explicit groups: {train_groups}')
    elif max_groups:
        train_groups = train_groups[:max_groups]
        print(f'[max_groups] limiting to {len(train_groups)} groups for fast testing')

    if visualize:
        viz_dir = os.path.join(logdir, 'viz')
        viz_keys = {
            os.path.join(train_data_path, f'{g}#0', f'{g}#0.flac')
            for g in train_groups[:10]
        }
        notes_json_path = os.path.join(logdir, 'notes_log.json')
    else:
        viz_dir = None
        viz_keys = None
        notes_json_path = None

    conversion_map = None
    instrument_map = [] if adapter_mode else None
    dataset = EMDATASET(audio_path=train_data_path,
                        labels_path=labels_path,
                        groups=train_groups,
                        sequence_length=sequence_length,
                        seed=random_seed,
                        device=DEFAULT_DEVICE,
                        instrument_map=instrument_map,
                        conversion_map=conversion_map)
    print('len dataset', len(dataset), len(dataset.data))

    # --- Load the transcriber exactly as train.py does -------------------------
    if adapter_mode:
        from onsets_and_frames.ast_model import EffNetb0
        from onsets_and_frames.transcriber import AMTAdapter
        backbone = EffNetb0()
        backbone.load_state_dict(
            torch.load(transcriber_ckpt, map_location='cpu', weights_only=False),
            strict=False,
        )
        transcriber = AMTAdapter(backbone).to(device)
        set_diff(transcriber.backbone.effnet.conv_stem, False)
        set_diff(transcriber.backbone.effnet.blocks[:4], False)
    elif not multi_ckpt:
        model_complexity = 64 if '64' in transcriber_ckpt else 48
        saved_transcriber = torch.load(transcriber_ckpt).cpu()
        transcriber = OnsetsAndFrames(N_MELS, (MAX_MIDI - MIN_MIDI + 1),
                                      model_complexity,
                                      onset_complexity=1., n_instruments=len(dataset.instruments) + 1).to(device)
        load_weights(transcriber, saved_transcriber, n_instruments=len(dataset.instruments) + 1)
    else:
        transcriber = torch.load(transcriber_ckpt).to(device)

    parallel_transcriber = DataParallel(transcriber, device_ids=[0])

    # --- The E-step, iterated (feedback loop, NO M-step) ------------------------
    # epoch 1 : pseudo_1 = E-step(model_prediction, unaligned_midi)      <- dataset.update_pts
    # epoch k : pseudo_k = E-step(pseudo_{k-1},      unaligned_midi)      <- harness feedback align
    # The model never changes, so with a fixed prediction this converges in a few epochs; the
    # per-epoch viz (diag + stacked piano-roll) lets you SEE whether/how fast it settles, and the
    # per-epoch [verify] text confirms every epoch stays content-preserving. epochs>=2 run on CPU.
    keep_content_on = os.environ.get('KEEP_MIDI_CONTENT', '0') == '1'
    epoch_labels = {}   # {epoch_tag: {seg_key: [[on_s, off_s, midi], ...]}} -> estep_labels.json
    # 'epoch00_unaligned' = the raw unaligned MIDI notes (input, NO DTW) -> the alignment floor,
    # so test_estep_only can measure what the warp actually buys over using the MIDI as-is.
    if save_labels_json:
        _fps0 = SAMPLE_RATE / HOP_LENGTH
        epoch_labels['epoch00_unaligned'] = {
            _parse_seg_key(f)[2]: _label_to_notes(d['unaligned_label'].numpy(), _fps0)
            for f, d in dataset.pts.items() if 'unaligned_label' in d
        }
    transcriber.eval()
    for epoch in range(1, epochs + 1):
        tag = f'epoch{epoch:02d}'
        print(f'\n===== E-step epoch {epoch}/{epochs}  ({tag}) =====')
        if epoch == 1:
            with torch.no_grad():
                dataset.update_pts(parallel_transcriber,
                                   POS=POS,
                                   NEG=NEG,
                                   to_save=os.path.join(logdir, 'alignments', tag),
                                   first=first,
                                   update=update,
                                   BEST_BON=best_bon,
                                   viz_dir=viz_dir,
                                   viz_keys=viz_keys,
                                   viz_tag=tag,
                                   gt_json_path=gt_json_path,
                                   notes_json_path=notes_json_path,
                                   )
        else:
            # Feedback E-step: re-align each MIDI to the PREVIOUS epoch's pseudo-label (data['label']).
            _feedback_estep(dataset, viz_dir, viz_keys, tag, keep_content_on, POS, NEG, dtw_w=dtw_w,
                            soft_dtw=bool(SOFT_DTW), soft_dtw_gamma=SOFT_DTW_GAMMA, label_smooth=LABEL_SMOOTH)

        # Per-epoch content check (text only): confirm this epoch added/dropped/merged no notes.
        if update and verify_content:
            _verify_content(dataset, tag)

        # Per-epoch offset-source breakdown: did MIDI duration or the frame-extension set note ends?
        _offset_source_report(dataset, tag, SAMPLE_RATE / HOP_LENGTH)

        # Snapshot this epoch's pseudo-labels as notes (for test_estep_only.py vs GT).
        if save_labels_json:
            epoch_labels[tag] = _collect_epoch_labels(dataset, SAMPLE_RATE / HOP_LENGTH)

    if save_labels_json and epoch_labels:
        _lp = os.path.join(logdir, 'estep_labels.json')
        with open(_lp, 'w') as _f:
            json.dump(epoch_labels, _f)
        print(f'[labels] saved {len(epoch_labels)} epoch(s) of pseudo-label notes to {_lp}')

    print(f'[done] {epochs} E-step epoch(s) complete. Alignments/viz under {logdir}')
