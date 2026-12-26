"""Robust octave adjustment for hakka/data_261221 (replaces the median rule of build_dataset.py).

For each verse: pyin f0 of the vocal clip -> semitone histogram h_sung (voiced frames);
XML duration-weighted pitch histogram h_xml. For k in {-2..+2} octaves score(k) = cosine(h_sung, roll(h_xml, 12k))
(both lightly smoothed). Scores are SUMMED over the verses of the same (song, singer) — the same singer does not
change octave inside a song — and the best k is applied to every verse of that singer.
Writes xml_octave/ (from xml_original/), octave_log.csv, manifest.csv:octave_shift.  f0 cached in data_261221/f0/.
"""
import os
import sys
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_dataset as B  # noqa: E402

DST = B.DST
KS = (-2, -1, 0, 1, 2)


def f0_job(args):
    song, verse = args
    out = os.path.join(DST, 'f0', song, f'verse_{verse}.npz')
    if os.path.isfile(out):
        return out
    import librosa
    import soundfile as sf
    y, sr = sf.read(os.path.join(DST, 'audio', song, f'verse_{verse}.wav'))
    y = y.mean(1) if y.ndim > 1 else y
    y = librosa.resample(y, orig_sr=sr, target_sr=16000)
    f, v, p = librosa.pyin(y, fmin=70, fmax=1000, sr=16000, hop_length=320)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(out, f0=f, voiced=v, prob=p)
    return out


def hist_sung(song, verse):
    import librosa
    z = np.load(os.path.join(DST, 'f0', song, f'verse_{verse}.npz'))
    f = z['f0'][z['voiced'] & (z['prob'] > 0.5) & ~np.isnan(z['f0'])]
    m = np.round(librosa.hz_to_midi(f)).astype(int)
    h = np.bincount(np.clip(m, 0, 127), minlength=128).astype(float)
    return h


def hist_xml(song, verse):
    from frame_dtw_align import parse_score_xml
    notes, _ = parse_score_xml(os.path.join(DST, 'xml_original', f'{song}_verse_{verse}.xml'))
    h = np.zeros(128)
    for _, du, p in notes:
        h[int(p)] += du
    return h


def smooth(h):
    return np.convolve(h, [.25, .5, .25], mode='same')


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def main():
    sys.path.insert(0, '/data/hakka/mynoteem_new/framedtw')
    m = pd.read_csv(os.path.join(DST, 'manifest.csv'), dtype={'verse': str})
    with ProcessPoolExecutor(6) as ex:
        list(ex.map(f0_job, list(zip(m.song, m.verse))))
    singer = {}
    for song in m.song.unique():
        L = pd.read_csv(os.path.join(DST, 'lyrics_csv', f'{song}.csv'), dtype={'Verse': str})
        singer.update({(song, v): s for v, s in L.groupby('Verse').Singer.first().items()})
    rows = []
    for r in m.itertuples():
        hs, hx = smooth(hist_sung(r.song, r.verse)), smooth(hist_xml(r.song, r.verse))
        sc = {k: cos(hs, np.roll(hx, 12 * k)) for k in KS}
        rows.append(dict(song=r.song, verse=r.verse, singer=singer.get((r.song, r.verse), '?'),
                         **{f'score_{k:+d}': sc[k] for k in KS}, k_verse=max(sc, key=sc.get),
                         xml_median_midi=float(np.median(np.nonzero(hx)[0])) if hx.any() else np.nan,
                         sung_median_midi=float(np.average(np.arange(128), weights=hs)) if hs.sum() else np.nan,
                         n_voiced=int(hist_sung(r.song, r.verse).sum())))
    o = pd.DataFrame(rows)
    best = {}
    for (song, sg), g in o.groupby(['song', 'singer']):
        tot = {k: g[f'score_{k:+d}'].sum() for k in KS}
        best[(song, sg)] = max(tot, key=tot.get)
    o['k_singer'] = [best[(a, b)] for a, b in zip(o.song, o.singer)]
    o['octave_shift'] = 12 * o.k_singer
    o['verse_disagrees'] = o.k_verse != o.k_singer
    for r in o.itertuples():
        tree = ET.parse(os.path.join(DST, 'xml_original', f'{r.song}_verse_{r.verse}.xml'))
        B.write_xml(B.xml_transpose_octaves(tree, int(r.k_singer)), os.path.join(DST, 'xml_octave', f'{r.song}_verse_{r.verse}.xml'))
    o.to_csv(os.path.join(DST, 'octave_log.csv'), index=False)
    m['octave_shift'] = o.octave_shift.values
    m.to_csv(os.path.join(DST, 'manifest.csv'), index=False)
    print(o.groupby(['song', 'singer']).agg(n=('verse', 'size'), shift=('octave_shift', 'first'),
                                             disagree=('verse_disagrees', 'sum')).to_string())
    print(o[o.verse_disagrees][['song', 'verse', 'singer', 'k_verse', 'k_singer'] + [f'score_{k:+d}' for k in KS]].round(3).to_string())


if __name__ == '__main__':
    main()
