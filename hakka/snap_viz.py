"""framedtw-style panels: basic-pitch posteriorgram heatmap + snapped score notes (boxes),
for coarse vs greedy vs bipartite snapping — the same top-panel format as framedtw_viz/.

Usage:
    python hakka/snap_viz.py --stem "1_33-2HL-212B勸賭歌_verse_01" --b-ms 200
    python hakka/snap_viz.py --most-different --b-ms 200     # auto-pick the clearest verse
"""
import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import snap

ROOT = os.path.dirname(HERE)
NOTE_DIR = os.path.join(ROOT, 'framedtw', 'runs', snap.RUN, 'frames')   # basic-pitch 'note' posteriorgram
OUT_DIR = os.path.join(ROOT, 'runs', '261128_snap')


def load_note_post(stem):
    z = np.load(os.path.join(NOTE_DIR, f'{stem}.npz'))
    note = z['note'].astype(np.float32)                 # (T,88)
    fps = note.shape[0] / 30.0                          # ~86 fps (30 s verses)
    return note, fps


def variants(stem, B_ms):
    post_on, fps_on = snap.load_bp_onset(stem)
    notes = snap.load_coarse_notes(stem)
    out = {}
    for method in ['none', 'greedy', 'bipartite']:
        new, _ = snap.snap_notes(notes, post_on, fps_on, B_ms, method)
        out[method] = new
    return out


def pick_most_different(B_ms):
    best, bn = None, -1
    for s in snap.stems():
        v = variants(s, B_ms)
        nd = sum(abs(a[0] - b[0]) > 0.02 for a, b in zip(sorted(v['greedy']), sorted(v['bipartite'])))
        if nd > bn:
            bn, best = nd, s
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stem', default='1_33-2HL-212B勸賭歌_verse_01')
    ap.add_argument('--b-ms', type=float, default=200)
    ap.add_argument('--most-different', action='store_true')
    ap.add_argument('--zoom', action='store_true', help='crop to the time region where greedy != bipartite')
    args = ap.parse_args()
    stem = pick_most_different(args.b_ms) if args.most_different else args.stem

    note, fps = load_note_post(stem)
    T = note.shape[0]
    v = variants(stem, args.b_ms)
    allm = [m for nn in v.values() for (_, _, m) in nn]
    plo, phi = max(21, min(allm) - 4), min(108, max(allm) + 4)
    klo, khi = plo - 21, phi - 21

    # optional zoom to where greedy and bipartite differ (so the sub-200ms shifts are visible)
    xlim = None
    if args.zoom:
        diffs = [min(a[0], b[0]) for a, b in zip(sorted(v['greedy']), sorted(v['bipartite']))
                 if abs(a[0] - b[0]) > 0.02]
        if diffs:
            xlim = (max(0, min(diffs) - 1.5), min(T / fps, max(diffs) + 1.5))

    labels = {'none': 'coarse framedtw (M_seq, no snap)', 'greedy': 'greedy snap', 'bipartite': 'bipartite snap'}
    colors = {'none': '#00e5ff', 'greedy': '#ff5d5d', 'bipartite': '#4fabff'}
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    fig.suptitle(f'{stem} — basic-pitch posteriorgram + snapped score notes  (B={args.b_ms:.0f} ms)',
                 fontsize=14, fontweight='bold')
    for ax, method in zip(axes, ['none', 'greedy', 'bipartite']):
        ax.imshow(note[:, klo:khi + 1].T, origin='lower', aspect='auto', cmap='magma',
                  extent=[0, T / fps, plo - 0.5, phi + 0.5], vmax=np.percentile(note, 99.5))
        for on, off, m in v[method]:
            ax.add_patch(Rectangle((on, m - 0.5), max(off - on, 0.03), 1.0, fill=False,
                                   edgecolor=colors[method], lw=1.6))
            ax.plot([on, on], [m - 0.5, m + 0.5], color=colors[method], lw=2.2)   # onset edge
        ax.set_ylabel('MIDI pitch'); ax.set_ylim(plo - 1, phi + 1)
        if xlim:
            ax.set_xlim(*xlim)
        ax.set_title(f'{labels[method]}  ({len(v[method])} notes)', fontsize=11, loc='left', color=colors[method])
    axes[-1].set_xlabel('audio time (s)')
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    tag = '_zoom' if args.zoom else ''
    out = os.path.join(OUT_DIR, f'snap_panels_{stem}{tag}.png')
    plt.savefig(out, dpi=135, bbox_inches='tight'); plt.close(fig)
    print('saved', out)


if __name__ == '__main__':
    main()
