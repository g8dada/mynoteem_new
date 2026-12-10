"""Approach A: train basic-pitch (PyTorch port) in a NoteEM-style M-step on Hakka.

E-step (done externally, one-shot for now): framedtw already aligned each XML score to the audio
using basic-pitch's RAW posteriorgram (no peak-picking) -> framedtw_midi/<stem>.mid = pseudo-labels.
M-step (here): fine-tune basic-pitch's note+onset heads on those labels (contour frozen — a score
has no pitch-bend target). Front-end (HCQT) is frozen and precomputed via onnxruntime.

Does NOT touch train.py / dataset.py (adapter & non-adapter modes untouched).

Usage:
    python train_basicpitch.py --epochs 20 --lr 1e-3 --pos-weight 50
Outputs under --logdir (default runs/261202_hakka_bp_ft):
    model_finetuned.pt, metrics.json, loss_curve.png
"""
import argparse, glob, json, os, random, sys
import numpy as np
import librosa
import pretty_midi
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from onsets_and_frames.basic_pitch_torch import (
    BasicPitchTorch, HCQTExtractor, run_on_batch,
    AUDIO_N_SAMPLES, BP_SR, ANNOT_FPS, N_FRAMES, N_KEYS, MIDI_LOW)

AUDIO_ROOT = os.path.join(HERE, 'hakka', 'data', 'wav_sentence_first_10_songs')
XML_DIR = os.path.join(HERE, 'hakka', 'data', 'expert_real_xml')
MIDI_DIR = os.path.join(HERE, 'framedtw', 'runs', '261127_expert_real_10songs', 'framedtw_midi')
CACHE_DIR = os.path.join(HERE, 'hakka', 'bp_hcqt_cache')
sys.path.insert(0, os.path.join(HERE, 'framedtw'))
from frame_dtw_align import align as framedtw_align, parse_score_xml   # E-step core (reused)
WIN_HOP_S = 1.0          # 50% overlap between 2 s windows
ONSET_THRESH = 0.5
TOL = max(1, int(round(0.05 * ANNOT_FPS)))   # 50 ms onset-match tolerance (~4 frames @86fps)


def _notes(stem):
    pm = pretty_midi.PrettyMIDI(os.path.join(MIDI_DIR, f'{stem}.mid'))
    return sorted((n.start, n.end, int(n.pitch)) for inst in pm.instruments for n in inst.notes if n.end > n.start)


def _targets(notes, w0):
    """note/onset (N_FRAMES,88) binary targets for the 2 s window starting at time w0."""
    note = np.zeros((N_FRAMES, N_KEYS), np.float32)
    onset = np.zeros((N_FRAMES, N_KEYS), np.float32)
    for on, off, midi in notes:
        k = midi - MIDI_LOW
        if k < 0 or k >= N_KEYS:
            continue
        f_on = (on - w0) * ANNOT_FPS
        f_off = (off - w0) * ANNOT_FPS
        if f_off < 0 or f_on >= N_FRAMES:
            continue
        a, b = max(0, int(round(f_on))), min(N_FRAMES, int(round(f_off)))
        note[a:b, k] = 1.0
        if 0 <= int(round(f_on)) < N_FRAMES:
            onset[int(round(f_on)), k] = 1.0
    return note, onset


def build_cache(stems):
    os.makedirs(CACHE_DIR, exist_ok=True)
    ext = None
    for stem in stems:
        out = os.path.join(CACHE_DIR, f'{stem}.npz')
        if os.path.isfile(out):
            continue
        song, vtag = stem.rsplit('_verse_', 1)
        wav = os.path.join(AUDIO_ROOT, song, f'verse_{vtag}.wav')
        if not os.path.isfile(wav):
            print('  no wav:', stem); continue
        if ext is None:
            ext = HCQTExtractor()
        y, _ = librosa.load(wav, sr=BP_SR, mono=True)
        notes = _notes(stem)
        hop = int(WIN_HOP_S * BP_SR)
        starts = list(range(0, max(1, len(y) - AUDIO_N_SAMPLES + 1), hop)) or [0]
        H, NT, OT = [], [], []
        for s0 in starts:
            H.append(ext(y[s0:s0 + AUDIO_N_SAMPLES]).astype(np.float16))
            nt, ot = _targets(notes, s0 / BP_SR)
            NT.append(nt.astype(np.uint8)); OT.append(ot.astype(np.uint8))
        np.savez_compressed(out, hcqt=np.stack(H), note=np.stack(NT), onset=np.stack(OT))
        print(f'  cached {stem}: {len(starts)} windows')


def pitch_roll(hcqt, note, onset, s):
    """Pitch-shift augmentation in HCQT feature space: shift the harmonic CQT by s semitones
    (= s*3 contour bins) and the note/onset labels by s keys, zero-padding the vacated edge.
    Faithful because the HCQT's fundamental+harmonics all move up/down together by s semitones."""
    if s == 0:
        return hcqt, note, onset
    b = s * 3
    h = torch.zeros_like(hcqt); n = torch.zeros_like(note); o = torch.zeros_like(onset)
    if s > 0:                                   # shift UP: content -> higher bins/keys
        h[..., b:] = hcqt[..., :hcqt.shape[-1] - b]
        n[..., s:] = note[..., :note.shape[-1] - s]; o[..., s:] = onset[..., :onset.shape[-1] - s]
    else:                                       # shift DOWN
        h[..., :hcqt.shape[-1] + b] = hcqt[..., -b:]
        n[..., :note.shape[-1] + s] = note[..., -s:]; o[..., :onset.shape[-1] + s] = onset[..., -s:]
    return h, n, o


def load_gpu(stems, device):
    """Preload all windows of these verses onto the GPU: hcqt (N,8,172,264) float16,
    note/onset (N,172,88) float32 (the ORIGINAL framedtw labels), and per-verse spans
    [(stem, start, W)] so the E-step can re-rasterize targets per verse."""
    H, NT, OT, spans = [], [], [], []
    off = 0
    for stem in stems:
        z = np.load(os.path.join(CACHE_DIR, f'{stem}.npz'))
        W = z['hcqt'].shape[0]
        H.append(z['hcqt']); NT.append(z['note']); OT.append(z['onset'])
        spans.append((stem, off, W)); off += W
    hcqt = torch.from_numpy(np.concatenate(H)).to(device)                       # float16
    note = torch.from_numpy(np.concatenate(NT)).float().to(device)
    onset = torch.from_numpy(np.concatenate(OT)).float().to(device)
    return hcqt, note, onset, spans


_HOP_F = int(round(ANNOT_FPS * WIN_HOP_S))     # frames per window hop (~86 = 1 s)


def _resolve_xml(stem):
    """Find the MusicXML for a framedtw stem. Exact match first; else an XML whose base is a
    PREFIX of the stem base with the same verse number (MIDI stems sometimes add a subtitle)."""
    exact = os.path.join(XML_DIR, f'{stem}.xml')
    if os.path.isfile(exact):
        return exact
    if '_verse_' not in stem:
        return None
    base, vtag = stem.rsplit('_verse_', 1)
    for x in glob.glob(os.path.join(XML_DIR, f'*_verse_{vtag}.xml')):
        xb = os.path.basename(x).rsplit('_verse_', 1)[0]
        if base.startswith(xb):
            return x
    return None


@torch.no_grad()
def estep_targets(model, hcqt, spans, cur_note, cur_onset, device):
    """framedtw E-step with the CURRENT model: for each verse, stitch its windows' RAW note
    posteriorgram (no peak-pick) into a full-verse map, DTW-align the XML score to it, then
    re-rasterize per-window note/onset targets. Returns (note, onset) GPU tensors."""
    model.eval()
    # seed from current targets so verses without a resolvable XML keep their previous labels
    note_t = cur_note.cpu().numpy().copy()
    onset_t = cur_onset.cpu().numpy().copy()
    n_skip = 0
    for stem, start, W in spans:
        xml = _resolve_xml(stem)
        if xml is None:
            n_skip += 1
            continue
        nm = []
        for i in range(0, W, 64):
            nm.append(model(hcqt[start + i:start + min(i + 64, W)].float())['note'].cpu().numpy())
        nm = np.concatenate(nm)                               # (W,172,88) RAW note posteriorgram
        T_full = (W - 1) * _HOP_F + N_FRAMES
        full = np.zeros((T_full, N_KEYS), np.float32); cnt = np.zeros((T_full, 1), np.float32)
        for i in range(W):
            s = i * _HOP_F
            full[s:s + N_FRAMES] += nm[i]; cnt[s:s + N_FRAMES] += 1
        full /= np.maximum(cnt, 1)
        notes = parse_score_xml(xml)[0]
        aligned, _, _ = framedtw_align(full, notes)           # [(on_s, off_s, midi)]
        for i in range(W):
            nt, ot = _targets(aligned, i * WIN_HOP_S)
            note_t[start + i] = nt; onset_t[start + i] = ot
    if n_skip:
        print(f'[E-step] {n_skip} verses had no resolvable XML -> kept prior labels', flush=True)
    return torch.from_numpy(note_t).to(device), torch.from_numpy(onset_t).to(device)


def _dilate(x, tol):
    """Max-dilate a (N,T,88) bool/float tensor by ±tol along time (dim 1)."""
    y = x.permute(0, 2, 1)                                           # (N,88,T)
    y = F.max_pool1d(y.float(), kernel_size=2 * tol + 1, stride=1, padding=tol)
    return y.permute(0, 2, 1) > 0.5


@torch.no_grad()
def eval_onset_f1(model, data, device, bs=64):
    """Peak-picked onset P/R/F1 vs aligned-score onsets @50 ms, batched on GPU."""
    model.eval()
    hcqt, _, onset = data
    tp = fp = fn = 0
    for i in range(0, hcqt.shape[0], bs):
        op = model(hcqt[i:i + bs].float())['onset']                 # (b,172,88)
        pk = torch.ones_like(op, dtype=torch.bool)
        pk[:, 1:] &= op[:, 1:] >= op[:, :-1]; pk[:, :-1] &= op[:, :-1] >= op[:, 1:]
        pred = (op * pk) > ONSET_THRESH
        gt = onset[i:i + bs] > 0.5
        gd = _dilate(gt, TOL); pd = _dilate(pred, TOL)
        tp += int((pred & gd).sum()); fp += int((pred & ~gd).sum()); fn += int((gt & ~pd).sum())
    p = tp / (tp + fp + 1e-9); r = tp / (tp + fn + 1e-9)
    return {'precision': p, 'recall': r, 'f1': 2 * p * r / (p + r + 1e-9), 'tp': tp, 'fp': fp, 'fn': fn}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--pos-weight', type=float, default=50.)
    ap.add_argument('--pitch-shift', type=int, default=0,
                    help='max semitones for on-the-fly pitch-shift augmentation (0 = off; e.g. 2 = ±2)')
    ap.add_argument('--iters', type=int, default=1,
                    help='EM iterations. 1 = one-shot (cached framedtw labels). >1 re-aligns the XML to '
                         'the UPDATED model raw posteriorgram each iter (framedtw E-step).')
    ap.add_argument('--val-frac', type=float, default=0.15)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--logdir', default=os.path.join(HERE, 'runs', '261202_hakka_bp_ft'))
    args = ap.parse_args()
    os.makedirs(args.logdir, exist_ok=True)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    assert device == 'cuda', 'CUDA not available — refusing to run on CPU'
    print(f'[device] {device} ({torch.cuda.get_device_name(0)})', flush=True)

    def _has_wav(stem):
        if '_verse_' not in stem:
            return False
        song, vtag = stem.rsplit('_verse_', 1)
        return os.path.isfile(os.path.join(AUDIO_ROOT, song, f'verse_{vtag}.wav'))
    stems = sorted(s for s in (os.path.basename(m)[:-4] for m in glob.glob(os.path.join(MIDI_DIR, '*.mid')))
                   if _has_wav(s))
    print(f'[data] {len(stems)} verses; building HCQT cache...')
    build_cache(stems)
    random.shuffle(stems)
    n_val = max(1, int(len(stems) * args.val_frac))
    val, train = stems[:n_val], stems[n_val:]
    print(f'[split] {len(train)} train / {len(val)} val verses')

    print('[load] moving cached windows to GPU...', flush=True)
    tr_hcqt, tr_note, tr_onset, tr_spans = load_gpu(train, device)
    val_data = load_gpu(val, device)[:3]   # eval always vs the FIXED cached framedtw reference
    print(f'[load] train {tr_hcqt.shape[0]} windows / val {val_data[0].shape[0]} windows on {device}', flush=True)

    model = BasicPitchTorch().to(device)
    pre = eval_onset_f1(model, val_data, device)
    print(f'[pretrained] val onset P={pre["precision"]:.3f} R={pre["recall"]:.3f} F1={pre["f1"]:.3f} @50ms', flush=True)

    model.freeze_except_note_onset()
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    N = tr_hcqt.shape[0]; bs = args.batch_size
    g = torch.Generator().manual_seed(args.seed)
    curve, per_iter = [], []
    for it in range(1, args.iters + 1):
        if it > 1:   # E-step: re-align XML to the updated model's raw posteriorgram
            print(f'[E-step {it}] re-aligning {len(tr_spans)} verses with the updated model...', flush=True)
            tr_note, tr_onset = estep_targets(model, tr_hcqt, tr_spans, tr_note, tr_onset, device)
        for epoch in range(1, args.epochs + 1):
            model.train(); ep = []
            perm = torch.randperm(N, generator=g)
            for i in range(0, N - bs + 1, bs):
                idx = perm[i:i + bs]
                h, nt, ot = tr_hcqt[idx].float(), tr_note[idx], tr_onset[idx]
                if args.pitch_shift > 0:
                    s = int(torch.randint(-args.pitch_shift, args.pitch_shift + 1, (1,), generator=g).item())
                    h, nt, ot = pitch_roll(h, nt, ot, s)
                b = {'hcqt': h, 'note': nt, 'onset': ot}
                _, losses = run_on_batch(model, b, pos_weight=args.pos_weight)
                loss = sum(losses.values())
                opt.zero_grad(); loss.backward(); opt.step(); ep.append(loss.item())
            curve.append(float(np.mean(ep)))
        ev = eval_onset_f1(model, val_data, device)
        per_iter.append(ev)
        print(f'[iter {it}] M-step done; val onset P={ev["precision"]:.3f} R={ev["recall"]:.3f} '
              f'F1={ev["f1"]:.3f} @50ms (loss {curve[-1]:.4f})', flush=True)

    post = per_iter[-1]
    print(f'[done] pretrained F1={pre["f1"]:.3f} -> final F1={post["f1"]:.3f} '
          f'({post["f1"]-pre["f1"]:+.3f}) over {args.iters} iters.  {args.logdir}', flush=True)
    torch.save(model.state_dict(), os.path.join(args.logdir, 'model_finetuned.pt'))
    json.dump({'pretrained': pre, 'finetuned': post, 'delta_f1': post['f1'] - pre['f1'],
               'per_iter': per_iter, 'n_train': len(train), 'n_val': len(val),
               'epochs': args.epochs, 'iters': args.iters, 'lr': args.lr,
               'pos_weight': args.pos_weight, 'loss_curve': curve},
              open(os.path.join(args.logdir, 'metrics.json'), 'w'), indent=2)
    plt.figure(figsize=(7, 4)); plt.plot(range(1, len(curve) + 1), curve, marker='o')
    plt.xlabel('epoch'); plt.ylabel('train loss'); plt.title('basic-pitch note+onset fine-tune (Hakka)')
    plt.grid(alpha=.3); plt.tight_layout(); plt.savefig(os.path.join(args.logdir, 'loss_curve.png'), dpi=130)


if __name__ == '__main__':
    main()
