"""Onset snapping: refine framedtw coarse alignment -> onset-level labels, greedy vs bipartite.

Implements the refinement step of Saha/Berendes/Mueller/Maman, "Snapping Matters" (arXiv:2606.11903,
last author = NoteEM author). Coarse per-note onsets M_seq (from framedtw frame-level DTW) are snapped,
per pitch, to peaks of basic-pitch's ONSET posteriorgram f^p within a +/-B window:

    greedy    : NoteEM-style left-to-right argmax with occupancy elimination (dataset.update_pts:969-990)
    bipartite : per-pitch one-to-one max-posterior matching (Eqs. 15-20); globally optimal, no collisions

Objective (Eq. 18): maximize sum over notes of f^p(snapped_frame). Bipartite >= greedy by construction;
the paper's claim is the GAP grows with the window B (the weakly-aligned regime). This module measures
exactly that and writes label variants (NoteEM TSVs) for the downstream fine-tune.

Usage:
    python hakka/snap.py metrics                      # mechanism comparison across B -> JSON + charts
    python hakka/snap.py gen --method bipartite --b-ms 120 --out hakka/noteem/tsv_bip120
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pretty_midi
from scipy.optimize import linear_sum_assignment

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RUN = '261127_expert_real_10songs'
MIDI_DIR = os.path.join(ROOT, 'framedtw', 'runs', RUN, 'framedtw_midi')
BP_ONSET_DIR = os.path.join(HERE, 'noteem_bp_onset')
MIDI_OFFSET = 21            # basic-pitch onset column 0 == MIDI 21
INSTRUMENT, VELOCITY = 52, 100
FORBID = 1e6               # cost for assigning a note outside its +/-B window


def load_bp_onset(stem):
    z = np.load(os.path.join(BP_ONSET_DIR, f'{stem}#0.npz'))   # onsets keyed by the '#0' clip
    return z['onset'].astype(np.float32), float(z['fps'])   # (T,88), fps(~86)


def load_coarse_notes(stem):
    """framedtw aligned MIDI -> list of (onset_s, offset_s, midi). These are M_seq."""
    pm = pretty_midi.PrettyMIDI(os.path.join(MIDI_DIR, f'{stem}.mid'))
    notes = [(n.start, n.end, int(n.pitch)) for inst in pm.instruments for n in inst.notes if n.end > n.start]
    return sorted(notes)


def _snap_pitch_greedy(coarse_frames, post, B, T):
    """NoteEM greedy: time-order; each note -> argmax posterior in window among frames not within
    +/-2 of an already-placed onset; if all occupied, argmax over the whole window (may overwrite)."""
    placed = np.zeros(T, bool)
    out = []
    for c in coarse_frames:                       # already time-sorted
        lo, hi = max(0, c - B), min(T, c + B + 1)
        win = np.arange(lo, hi)
        free = [t for t in win if not placed[max(0, t - 2):t + 3].any()]
        cand = np.array(free) if free else win
        t = int(cand[np.argmax(post[cand])])
        placed[t] = True
        out.append(t)
    return out


def _snap_pitch_bipartite(coarse_frames, post, B, T):
    """Per-pitch optimal one-to-one matching (Eqs.18-20) via Hungarian on a cost matrix over the
    contiguous candidate range; out-of-window assignments are forbidden (FORBID) unless unavoidable."""
    k = len(coarse_frames)
    lo = max(0, min(coarse_frames) - B)
    hi = min(T, max(coarse_frames) + B + 1)
    cols = np.arange(lo, hi)
    if len(cols) < k:                              # guarantee a full matching exists
        cols = np.arange(lo, min(T, lo + k))
    cost = np.full((k, len(cols)), FORBID, np.float64)
    for n, c in enumerate(coarse_frames):
        inwin = np.abs(cols - c) <= B
        cost[n, inwin] = -post[cols[inwin]]        # minimize -posterior == maximize posterior
    r, cc = linear_sum_assignment(cost)
    out = [0] * k
    for n, j in zip(r, cc):
        out[n] = int(cols[j])
    return out


def snap_notes(notes, post, fps, B_ms, method):
    """Return (new_notes, captured_list) where captured = posterior at each snapped onset frame.
    method in {'none','greedy','bipartite'}; B_ms = window half-width in milliseconds."""
    T = post.shape[0]
    B = int(round(B_ms / 1000.0 * fps))
    # group note indices by pitch, keep time order
    by_pitch = {}
    for idx, (on, off, midi) in enumerate(notes):
        by_pitch.setdefault(midi, []).append(idx)
    new = list(notes)
    captured = []
    for midi, idxs in by_pitch.items():
        k = midi - MIDI_OFFSET
        if k < 0 or k >= post.shape[1]:
            for i in idxs:
                captured.append(0.0)
            continue
        f_post = post[:, k]
        coarse = [min(T - 1, max(0, int(round(notes[i][0] * fps)))) for i in idxs]
        if method == 'none':
            snapped = coarse
        elif method == 'greedy':
            snapped = _snap_pitch_greedy(coarse, f_post, B, T)
        else:
            snapped = _snap_pitch_bipartite(coarse, f_post, B, T)
        for i, sf in zip(idxs, snapped):
            on, off, midi = notes[i]
            dur = off - on
            new_on = sf / fps
            new[i] = (new_on, new_on + dur, midi)
            captured.append(float(f_post[sf]))
    return new, captured


def write_tsv(notes, out_dir, stem):
    d = os.path.join(out_dir, stem); os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, f'{stem}.tsv'), 'w') as f:
        f.write('# onset,offset,note,velocity,instrument\n')
        for on, off, midi in sorted(notes):
            f.write(f'{on:.6f}\t{off:.6f}\t{midi:.6f}\t{VELOCITY:.6f}\t{INSTRUMENT:.6f}\n')


def stems():
    return sorted(os.path.basename(m)[:-4] for m in glob.glob(os.path.join(MIDI_DIR, '*.mid'))
                  if os.path.isfile(os.path.join(BP_ONSET_DIR, os.path.basename(m)[:-4] + '#0.npz')))


def cmd_metrics(args):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    Bgrid = [25, 50, 100, 200, 400]            # window half-width (ms)
    res = {'B_ms': Bgrid, 'greedy_captured': [], 'bipartite_captured': [],
           'greedy_collisions': [], 'bipartite_collisions': [], 'n_notes': 0}
    sts = stems()
    for B in Bgrid:
        gcap, bcap, gcol, bcol, ntot = 0.0, 0.0, 0, 0, 0
        def dup_count(new_notes):   # notes collapsed onto an identical (pitch, onset-frame)
            seen, d = set(), 0
            for on, off, midi in new_notes:
                key = (midi, round(on, 4))
                d += key in seen; seen.add(key)
            return d
        for s in sts:
            post, fps = load_bp_onset(s); notes = load_coarse_notes(s)
            gnew, gc = snap_notes(notes, post, fps, B, 'greedy')
            bnew, bc = snap_notes(notes, post, fps, B, 'bipartite')
            gcap += float(np.sum(gc)); bcap += float(np.sum(bc)); ntot += len(notes)
            gcol += dup_count(gnew); bcol += dup_count(bnew)
        res['greedy_captured'].append(gcap / max(1, ntot))
        res['bipartite_captured'].append(bcap / max(1, ntot))
        res['greedy_collisions'].append(gcol); res['bipartite_collisions'].append(bcol)
        res['n_notes'] = ntot
        print(f'[B={B:3d}ms] captured greedy={gcap/ntot:.4f} bipartite={bcap/ntot:.4f} '
              f'(+{(bcap-gcap)/ntot:.4f}) | collisions greedy={gcol} bipartite={bcol}')
    os.makedirs(args.out, exist_ok=True)
    json.dump(res, open(os.path.join(args.out, 'snap_metrics.json'), 'w'), indent=2)
    # chart 1: captured posterior vs B
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    ax[0].plot(Bgrid, res['greedy_captured'], 'o-', color='#D65F5F', label='greedy (NoteEM)')
    ax[0].plot(Bgrid, res['bipartite_captured'], 's-', color='#4878CF', label='bipartite (paper)')
    ax[0].set_xlabel('snapping window B (ms)'); ax[0].set_ylabel('mean onset-posterior captured (Eq.18)')
    ax[0].set_title('Objective: posterior evidence under the snapped onsets'); ax[0].legend(); ax[0].grid(alpha=0.3)
    ax[1].plot(Bgrid, res['greedy_collisions'], 'o-', color='#D65F5F', label='greedy')
    ax[1].plot(Bgrid, res['bipartite_collisions'], 's-', color='#4878CF', label='bipartite')
    ax[1].set_xlabel('snapping window B (ms)'); ax[1].set_ylabel('# duplicate (collapsed) onsets')
    ax[1].set_title('Collisions: notes greedy collapses onto one frame'); ax[1].legend(); ax[1].grid(alpha=0.3)
    plt.tight_layout(); p = os.path.join(args.out, 'snap_mechanism.png')
    plt.savefig(p, dpi=140, bbox_inches='tight'); plt.close(fig)
    print('saved', p)


def cmd_gen(args):
    sts = stems()
    for s in sts:
        post, fps = load_bp_onset(s); notes = load_coarse_notes(s)
        new, _ = snap_notes(notes, post, fps, args.b_ms, args.method)
        write_tsv(new, args.out, s)
    print(f'[gen] {args.method} B={args.b_ms}ms -> {len(sts)} verses in {args.out}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    m = sub.add_parser('metrics'); m.add_argument('--out', default=os.path.join(ROOT, 'runs', '261128_snap'))
    g = sub.add_parser('gen')
    g.add_argument('--method', choices=['none', 'greedy', 'bipartite'], required=True)
    g.add_argument('--b-ms', type=float, default=120)
    g.add_argument('--out', required=True)
    a = ap.parse_args()
    (cmd_metrics if a.cmd == 'metrics' else cmd_gen)(a)
