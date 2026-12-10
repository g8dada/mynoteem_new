"""Piano-roll view of E-step labels vs manual GT on song 1 verses -> runs/261208_estep_v2/align_viz/."""
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C  # noqa: E402
import reliability as R  # noqa: E402
sys.path.insert(0, '/data/hakka/mynoteem_new/basic_pitch')
from viz_common import setup_cjk_font  # noqa: E402
setup_cjk_font()

OUT = os.path.join(C.OUT, 'align_viz')
lab = json.load(open(os.path.join(C.OUT, 'train_compare', 'labels_Astar.json')))
TAU = float(np.quantile(np.concatenate([lab[s]['rel'] for s in lab]), 0.30))   # same τ as training


def panel(ax, s, notes_est, g, note_map, times, color, title, masked=None):
    ax.imshow(note_map.T, origin='lower', aspect='auto', cmap='Greys', vmin=0, vmax=1.2, alpha=.55,
              extent=[times[0], times[-1], C.MIDI_LOW - .5, C.MIDI_LOW + 87.5])
    for (a, b, p) in g['ref']:
        ax.add_patch(Rectangle((a, p - .45), b - a, .9, color='#f4c542', alpha=.55, lw=0))
    for t in g['anchor_t']:
        ax.axvline(t, color='k', lw=.6, alpha=.55)
    errs = {i: abs(notes_est[i][0] - t) for i, t in zip(g['anchor_idx'], g['anchor_t'])}
    for i, (a, b, p) in enumerate(notes_est):
        m = masked is not None and masked[i]
        ax.add_patch(Rectangle((a, p - .3), b - a, .6, fill=False, ec='#999999' if m else color,
                               lw=1.0 if m else 1.6, ls='--' if m else '-'))
        if i in errs:
            ax.plot(a, p + .75, 'v', ms=4.5, color='#2ca02c' if errs[i] <= .1 else '#d62728')
    w100 = np.mean([e <= .1 for e in errs.values()]) * 100
    med = np.median(list(errs.values())) * 1000
    ax.set_title(f'{title} — onsets ≤100 ms: {w100:.0f} %, median error {med:.0f} ms', fontsize=10, loc='left')
    return w100


def main():
    os.makedirs(OUT, exist_ok=True)
    for v in (6, 9, 14, 19):
        s = f'{C.TEST_SONG}_verse_{v:02d}'
        note_map, _, times = C.load_bp(s)
        g = C.load_gt(s)
        old = C.align_verse(s, alpha=0.0, legacy=True)
        new = C.align_verse(s, alpha=0.25)
        rel = R.per_note(new['score_frames'], new['path'], R.path_reliability(new['C'], new['path'], L=200, eps=17))
        notes, lyr = C.load_score(s)
        fig, axs = plt.subplots(2, 1, figsize=(16, 7.4), sharex=True)
        panel(axs[0], s, old['notes'], g, note_map, times, '#d62728', 'OLD E-step (framedtw, frame/86)')
        panel(axs[1], s, new['notes'], g, note_map, times, '#1f77b4',
              'NEW E-step (exact time, +0.25·f0, dashed grey = masked as unreliable)', masked=rel < TAU)
        ps = [p for _, _, p in g['ref']]
        for ax in axs:
            ax.set_ylim(min(ps) - 4, max(ps) + 5); ax.set_ylabel('MIDI (sung octave)')
        for i, t in zip(g['anchor_idx'], g['anchor_t']):
            axs[0].text(t, max(ps) + 3.6, lyr[i], fontsize=8, ha='center')
        axs[1].set_xlim(0, max(b for _, b, _ in g['ref']) + .8); axs[1].set_xlabel('time (s)')
        fig.suptitle(f'Song 1 verse {v}: yellow = GT notes (manual onsets, XML pitch), black lines = manual syllable taps, '
                     'boxes = E-step labels, ▼ green/red = onset within / beyond 100 ms', fontsize=10)
        plt.tight_layout(); plt.savefig(os.path.join(OUT, f'align_v{v:02d}.png'), dpi=120); plt.close()
        print(v, 'done', flush=True)


if __name__ == '__main__':
    main()
