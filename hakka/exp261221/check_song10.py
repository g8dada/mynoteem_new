"""Listening gate for the song-10 remap (DESIGN.md §1): one PNG per verse v15a..v23
(lyric line + octave-adjusted XML notes, stretched over the clip, on top of the basic-pitch Yn) and an index.md
with the wav to play. Output: runs/261221_attention/check_song10/
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib as L  # noqa: E402

SONG = '10_82-2HL-261B山歌比賽記(下)'
TAGS = ['14', '15a', '15b'] + [f'{v:02d}' for v in range(16, 24)]


def main():
    import importlib.util
    sp = importlib.util.spec_from_file_location('lib261211', os.path.join(L.ROOT, 'hakka', 'exp261211', 'lib.py'))
    L11 = importlib.util.module_from_spec(sp); sp.loader.exec_module(L11)
    plt = L11.plt_setup()
    out = os.path.join(L.OUT, 'check_song10'); os.makedirs(out, exist_ok=True)
    lyr = pd.read_csv(os.path.join(L.DATA, 'lyrics_csv', f'{SONG}.csv'), dtype={'Verse': str})
    md = ['# Song 10 listening check (v14 = known-good reference, v15a–v23 = remapped)', '',
          'Play each wav and check that the **first few syllables** you hear match the lyric line. '
          'Write OK / WRONG in the last column.', '',
          '| verse | wav | lyric line (XML/CSV) | picture | OK? |', '|---|---|---|---|---|']
    for tag in TAGS:
        s = L.stem(SONG, tag)
        z = np.load(L.bp_path(s, 0))
        yn = z['note']; t = L.frame_times(len(yn))
        notes = L.score_notes(s)
        end = float((notes[:, 0] + notes[:, 1]).max())
        text = ''.join(str(c) for c in lyr[lyr.Verse == tag].Char)
        fig, ax = plt.subplots(figsize=(15, 4))
        ax.imshow(yn.T, origin='lower', aspect='auto', cmap='Greys', extent=[t[0], t[-1], 20.5, 108.5], vmin=0, vmax=1)
        dur = t[-1]
        from frame_dtw_align import parse_score_xml
        _, ly = parse_score_xml(L.xml_path(s))
        for (on, du, p), l in zip(notes, ly):
            a = on / end * dur * .95 + dur * .02
            ax.add_patch(plt.Rectangle((a, p - .45), du / end * dur * .95, .9, fc='#ffb74d', alpha=.6))
            if l:
                ax.text(a, p + 1.2, l, fontsize=8)
        ax.set_ylim(notes[:, 2].min() - 6, notes[:, 2].max() + 6)
        ax.set_title(f'song 10 v{tag}: grey = basic-pitch Yn of the clip; orange = XML notes stretched evenly over the clip '
                     f'(only a rough guide)\n{text}', fontsize=10, loc='left')
        ax.set_xlabel('time (s)')
        plt.tight_layout(); fn = f'v{tag}.png'; plt.savefig(os.path.join(out, fn), dpi=110); plt.close()
        md.append(f'| {tag} | `{L.wav_path(s)}` | {text[:40]}… | [{fn}]({fn}) | |')
    open(os.path.join(out, 'index.md'), 'w').write('\n'.join(md) + '\n')
    print('wrote', out)


if __name__ == '__main__':
    main()
