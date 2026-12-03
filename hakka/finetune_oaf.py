"""A1: weakly-supervised fine-tune of OnsetsAndFrames on framedtw-aligned Hakka labels.

The framedtw alignment already placed each score note at audio-time (the E-step), so these
labels are FIXED supervised targets — NoteEM's internal DTW E-step is NOT run (re-aligning
already-aligned labels degrades them, measured on MIR-ST500). This is therefore a one-shot
supervised fine-tune, not iterated EM. Non-circular: the aligner (basic-pitch/framedtw) is a
different model than the trainee (OnsetsAndFrames).

Trains ONLY the onset stack (frame/offset/combined/velocity frozen), exactly like train.py's
non-adapter M-step. Evaluates the SAME held-out verses with the PRETRAINED vs the FINE-TUNED
model (frame-level onset P/R vs the framedtw labels, pitch block, ±2-frame tol) so the delta
answers "did fine-tuning help on unseen verses?".

Usage:
    python hakka/finetune_oaf.py [--epochs 20] [--lr 1e-4] [--val-frac 0.15] [--logdir ...]
Outputs (under --logdir, default runs/261128_hakka_ft_oaf):
    model_pretrained_eval.json, model_finetuned.pt, metrics.json, loss_curve.png,
    viz/<verse>.png  (label vs pretrained vs fine-tuned onsets)
"""
import argparse
import glob
import json
import os
import random

import sys

import numpy as np
import soundfile as sf
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)   # make the onsets_and_frames package importable from hakka/

from onsets_and_frames import OnsetsAndFrames, N_MELS, MIN_MIDI, MAX_MIDI, N_KEYS, HOP_LENGTH, SEQ_LEN
from onsets_and_frames.midi_utils import midi_to_frames
from onsets_and_frames.transcriber import load_weights
INSTRUMENTS = [52]                 # singing voice; n_channels = 2 (matches the TSVs)
N_CH = len(INSTRUMENTS) + 1
ONSET_THRESH = 0.5
TOL = 2                            # frame tolerance for onset P/R (~64 ms)


def set_diff(module, diff):
    for p in module.parameters():
        p.requires_grad = diff


def _load_verse(audio_dir, tsv_dir, stem):
    """Return (audio float[-1,1] (L,), label uint8 (T, 88*N_CH)) for one verse."""
    flac = os.path.join(audio_dir, f'{stem}#0', f'{stem}#0.flac')
    audio, sr = sf.read(flac, dtype='float32')
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    midi = np.loadtxt(os.path.join(tsv_dir, stem, f'{stem}.tsv'), delimiter='\t', skiprows=1, ndmin=2)
    label = midi_to_frames(midi, INSTRUMENTS)          # (T, 88*N_CH) uint8 {0,1,2,3}
    return torch.from_numpy(audio), label


def _compress(x):                                      # (T, 88*N_CH) -> (T, 88) max over instruments
    T = x.shape[0]
    return x.reshape(T, N_CH, N_KEYS).amax(dim=1)


class HakkaVerses(Dataset):
    """Windowed verses for training (random SEQ_LEN crop)."""
    def __init__(self, stems, audio_dir, tsv_dir):
        self.items = []
        for s in stems:
            audio, label = _load_verse(audio_dir, tsv_dir, s)
            self.items.append((s, audio, label))
        self.n_steps = SEQ_LEN // HOP_LENGTH

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        _, audio, label = self.items[i]
        T = label.shape[0]
        if T > self.n_steps:
            b = random.randint(0, T - self.n_steps)
        else:
            b = 0
        lab = label[b:b + self.n_steps]
        if lab.shape[0] < self.n_steps:
            lab = torch.cat([lab, torch.zeros(self.n_steps - lab.shape[0], lab.shape[1], dtype=lab.dtype)])
        a0 = b * HOP_LENGTH
        aud = audio[a0:a0 + SEQ_LEN]
        if aud.shape[0] < SEQ_LEN:
            aud = torch.cat([aud, torch.zeros(SEQ_LEN - aud.shape[0], dtype=aud.dtype)])
        onset = (lab == 3).float()
        return {
            'audio': aud,
            'onset': onset,                            # (n_steps, 88*N_CH)
            'offset': _compress((lab == 1).float()),   # (n_steps, 88)
            'frame': _compress((lab > 1).float()),     # (n_steps, 88)
        }


def _peak_pick(op, half=2):
    """Keep only frames that are a local max over ±half along time (per pitch)."""
    x = op.numpy() if hasattr(op, 'numpy') else op
    ismax = np.ones_like(x, bool)
    for d in range(1, half + 1):
        ismax[d:] &= x[d:] >= x[:-d]
        ismax[:-d] &= x[:-d] >= x[d:]
    return x * ismax


@torch.no_grad()
def eval_onsets(model, stems, audio_dir, tsv_dir, device, eval_tsv_dir=None):
    """Peak-picked onset P/R (pitch block, ±TOL) over FULL verses vs a FIXED reference label dir
    (eval_tsv_dir, default tsv_dir) so label variants are judged identically."""
    model.eval()
    ref_dir = eval_tsv_dir or tsv_dir
    tp = fp = fn = 0
    for s in stems:
        audio, _ = _load_verse(audio_dir, tsv_dir, s)
        _, label = _load_verse(audio_dir, ref_dir, s)                 # fixed eval reference
        mel_in = audio.unsqueeze(0).to(device)
        from onsets_and_frames.mel import melspectrogram
        mel = melspectrogram(mel_in[:, :-1]).transpose(-1, -2)
        onset_pred, _, _, _, _ = model(mel)
        op = onset_pred.squeeze(0).detach().cpu()[:, -N_KEYS:]        # (T,88) pitch block
        lab_on = (label == 3).float()[:, -N_KEYS:]                    # (T,88)
        T = min(op.shape[0], lab_on.shape[0])
        pred = (_peak_pick(op[:T]) > ONSET_THRESH)                    # peak-picked, sparse
        gt = (lab_on[:T] > 0).numpy()
        # dilate gt by TOL frames along time for tolerant matching
        gt_dil = gt.copy()
        for d in range(1, TOL + 1):
            gt_dil[d:] |= gt[:-d]; gt_dil[:-d] |= gt[d:]
        pred_dil = pred.copy()
        for d in range(1, TOL + 1):
            pred_dil[d:] |= pred[:-d]; pred_dil[:-d] |= pred[d:]
        tp += int((pred & gt_dil).sum())
        fp += int((pred & ~gt_dil).sum())
        fn += int((gt & ~pred_dil).sum())
    p = tp / (tp + fp + 1e-9)
    r = tp / (tp + fn + 1e-9)
    f1 = 2 * p * r / (p + r + 1e-9)
    return {'precision': p, 'recall': r, 'f1': f1, 'tp': tp, 'fp': fp, 'fn': fn}


@torch.no_grad()
def viz_verse(model_pt, model_ft, stem, audio_dir, tsv_dir, device, out_png):
    from onsets_and_frames.mel import melspectrogram
    audio, label = _load_verse(audio_dir, tsv_dir, stem)
    mel = melspectrogram(audio.unsqueeze(0).to(device)[:, :-1]).transpose(-1, -2)
    fps = 16000 / HOP_LENGTH
    rolls = {}
    for name, m in [('pretrained', model_pt), ('fine-tuned', model_ft)]:
        m.eval()
        op = m(mel)[0].squeeze(0).cpu()[:, -N_KEYS:]
        rolls[name] = (op > ONSET_THRESH).numpy()
    lab_on = (label == 3).float()[:, -N_KEYS:].numpy()
    fig, ax = plt.subplots(figsize=(13, 4))
    for arr, color, mk, lbl in [(lab_on, '#000', 's', 'framedtw label'),
                                 (rolls['pretrained'], '#D65F5F', 'x', 'pretrained'),
                                 (rolls['fine-tuned'], '#4878CF', '+', 'fine-tuned')]:
        ts, ks = np.where(arr)
        ax.scatter(ts / fps, ks + MIN_MIDI, s=18, c=color, marker=mk, label=lbl, alpha=0.7)
    ax.set_xlabel('time (s)'); ax.set_ylabel('MIDI pitch')
    ax.set_title(f'Onsets: label vs pretrained vs fine-tuned — {stem}', fontsize=11)
    ax.legend(loc='upper right', fontsize=9); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(out_png, dpi=130, bbox_inches='tight'); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--val-frac', type=float, default=0.15)
    ap.add_argument('--pos-weight', type=float, default=100.,
                    help='onset BCE positive weight; singing onsets are ~0.06%% of frames so this must be high')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--ckpt', default=os.path.join(ROOT, 'ckpts', 'model_64.pt'))
    ap.add_argument('--audio-dir', default=os.path.join(HERE, 'noteem', 'audio'))
    ap.add_argument('--tsv-dir', default=os.path.join(HERE, 'noteem', 'tsv'))
    ap.add_argument('--eval-tsv-dir', default=None,
                    help='fixed reference label dir for held-out eval (default = --tsv-dir)')
    ap.add_argument('--logdir', default=os.path.join(ROOT, 'runs', '261128_hakka_ft_oaf'))
    args = ap.parse_args()
    os.makedirs(args.logdir, exist_ok=True)
    os.makedirs(os.path.join(args.logdir, 'viz'), exist_ok=True)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    stems = sorted(d[:-len('#0')] for d in os.listdir(args.audio_dir) if d.endswith('#0'))
    random.shuffle(stems)
    n_val = max(1, int(len(stems) * args.val_frac))
    val_stems, train_stems = stems[:n_val], stems[n_val:]
    print(f'[split] {len(train_stems)} train / {len(val_stems)} val verses')

    model = OnsetsAndFrames(N_MELS, (MAX_MIDI - MIN_MIDI + 1), 64,
                            onset_complexity=1., n_instruments=N_CH).to(device)
    load_weights(model, torch.load(args.ckpt).cpu(), n_instruments=N_CH)
    # freeze everything but the onset stack (non-adapter M-step convention)
    for stack in [model.frame_stack, model.offset_stack, model.combined_stack, model.velocity_stack]:
        set_diff(stack, False)

    pre = eval_onsets(model, val_stems, args.audio_dir, args.tsv_dir, device, args.eval_tsv_dir)
    print(f'[pretrained] val onset  P={pre["precision"]:.3f} R={pre["recall"]:.3f} F1={pre["f1"]:.3f}')
    json.dump(pre, open(os.path.join(args.logdir, 'model_pretrained_eval.json'), 'w'), indent=2)
    import copy
    model_pt = copy.deepcopy(model)   # frozen pretrained snapshot for viz

    ds = HakkaVerses(train_stems, args.audio_dir, args.tsv_dir)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True,
                        generator=torch.Generator().manual_seed(args.seed))
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=1e-5)

    curve = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        ep_loss = []
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            _, losses = model.run_on_batch(batch, positive_weight=args.pos_weight,
                                           inv_positive_weight=args.pos_weight)
            loss = sum(losses.values())
            opt.zero_grad(); loss.backward(); opt.step()
            ep_loss.append(loss.item())
        m = float(np.mean(ep_loss))
        curve.append(m)
        print(f'[epoch {epoch:02d}] train loss {m:.4f}')

    post = eval_onsets(model, val_stems, args.audio_dir, args.tsv_dir, device, args.eval_tsv_dir)
    print(f'[fine-tuned] val onset  P={post["precision"]:.3f} R={post["recall"]:.3f} F1={post["f1"]:.3f}')

    torch.save(model, os.path.join(args.logdir, 'model_finetuned.pt'))
    json.dump({'pretrained': pre, 'finetuned': post,
               'delta_f1': post['f1'] - pre['f1'],
               'n_train': len(train_stems), 'n_val': len(val_stems),
               'epochs': args.epochs, 'lr': args.lr, 'loss_curve': curve},
              open(os.path.join(args.logdir, 'metrics.json'), 'w'), indent=2)

    plt.figure(figsize=(7, 4)); plt.plot(range(1, len(curve) + 1), curve, marker='o')
    plt.xlabel('epoch'); plt.ylabel('train loss'); plt.title('A1 fine-tune loss (OnsetsAndFrames)')
    plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(args.logdir, 'loss_curve.png'), dpi=130); plt.close()

    for s in val_stems[:6]:
        viz_verse(model_pt, model, s, args.audio_dir, args.tsv_dir, device,
                  os.path.join(args.logdir, 'viz', f'{s}.png'))

    print(f'\n[done] pretrained F1={pre["f1"]:.3f} -> fine-tuned F1={post["f1"]:.3f} '
          f'(delta {post["f1"]-pre["f1"]:+.3f}).  Results in {args.logdir}')


if __name__ == '__main__':
    main()
