"""Build hakka/data_261221 (DESIGN.md §1). Source data is only READ, never modified.

Sources: hakka/data/{expert_real_xml, expert_real_csv, wav_sentence_manual_csv, wav_vocals/htdemucs, csv_manual_ground_truth}
Usage:   python hakka/exp261221/build_dataset.py
"""
import copy, glob, json, os, re, shutil, sys
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd, soundfile as sf

SRC = '/data/hakka/mynoteem_new/hakka/data'
DST = '/data/hakka/mynoteem_new/hakka/data_261221'
TEST = '1_33-2HL-212B勸賭歌'
S10 = '10_82-2HL-261B山歌比賽記(下)'

# ---- verse-level decisions (DESIGN.md §1) ------------------------------------------------
RANGE = {'6_60-2HL-239B勸得好': range(1, 17), '7_63-2HL-242B立志成家': range(1, 11)}
EXCL_SONGS = {'15_160-1HL-339A茶樹開花(上)'}
S10_PENDING = ['15a', '15b'] + [f'{v:02d}' for v in range(16, 24)]   # listening gate not yet passed


def songs():
    return sorted({os.path.basename(f).rsplit('_verse_', 1)[0] for f in glob.glob(f'{SRC}/expert_real_xml/*_verse_*.xml')},
                  key=lambda s: int(s.split('_')[0]))


def src_dir(root, song):
    """folder in root whose name starts with the XML song key (wav folders may carry extra subtitles)."""
    c = [d for d in os.listdir(root) if d.startswith(song)]
    assert len(c) == 1, (root, song, c)
    return os.path.join(root, c[0])


def seg_pairs(song):
    t = np.sort(pd.read_csv(os.path.join(src_dir(f'{SRC}/wav_sentence_manual_csv', song), 'segmentation_points.csv')).TIME.values)
    assert len(t) % 2 == 0
    return t.reshape(-1, 2)


def verse_map(song):
    """[(verse_tag, xml_src_path, (start, end), xml_measure_slice or None)]"""
    segs = seg_pairs(song)
    xml = lambda v: f'{SRC}/expert_real_xml/{song}_verse_{v:02d}.xml'
    n_xml = len(glob.glob(f'{SRC}/expert_real_xml/{song}_verse_*.xml'))
    out = []
    if song == S10:
        for v in range(1, 15):
            out.append((f'{v:02d}', xml(v), tuple(segs[v - 1]), None))
        out.append(('15a', xml(15), tuple(segs[14]), (0, 16)))
        out.append(('15b', xml(15), tuple(segs[15]), (16, None)))
        for v in range(16, 24):
            out.append((f'{v:02d}', xml(v), tuple(segs[v]), None))
        return out
    assert len(segs) >= n_xml or song in RANGE, song
    for v in range(1, n_xml + 1):
        out.append((f'{v:02d}', xml(v), tuple(segs[v - 1]), None))
    return out


def split_rule(tags):
    """2 held-out verses: indices at 1/3 and 2/3 of the song's (sorted) usable verse list."""
    idx = np.linspace(0, len(tags) - 1, 4)[1:-1].round().astype(int)
    return [tags[i] for i in idx]


# ---- XML helpers --------------------------------------------------------------------------
STEPS = {'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}


def xml_slice(tree, sl):
    tree = copy.deepcopy(tree)
    part = tree.getroot().find('part')
    ms = part.findall('measure')
    first_attr = ms[0].find('attributes')
    keep = ms[sl[0]:sl[1]]
    for m in ms:
        if m not in keep:
            part.remove(m)
    if keep[0].find('attributes') is None and first_attr is not None:
        keep[0].insert(0, copy.deepcopy(first_attr))
    return tree


def xml_midis(tree):
    out = []
    for n in tree.getroot().iter('note'):
        p = n.find('pitch')
        if p is None or n.find('grace') is not None:
            continue
        a = p.find('alter')
        out.append(12 * (int(p.find('octave').text) + 1) + STEPS[p.find('step').text] + (int(float(a.text)) if a is not None else 0))
    return np.array(out)


def xml_lyrics(tree):
    return [n.find('lyric/text').text for n in tree.getroot().iter('note')
            if n.find('lyric/text') is not None and n.find('grace') is None]


def xml_transpose_octaves(tree, k):
    tree = copy.deepcopy(tree)
    for o in tree.getroot().iter('octave'):
        if o.text is not None and o.text.strip().lstrip('-').isdigit():
            o.text = str(int(o.text) + k)
    return tree


def write_xml(tree, path):
    tree.write(path, encoding='utf-8', xml_declaration=True)


def sung_median(wav):
    import librosa
    y, sr = sf.read(wav)
    y = y.mean(1) if y.ndim > 1 else y
    y = librosa.resample(y, orig_sr=sr, target_sr=16000)
    f, v, p = librosa.pyin(y, fmin=70, fmax=1000, sr=16000, hop_length=320)
    m = librosa.hz_to_midi(f[v & (p > 0.5) & ~np.isnan(f)])
    return float(np.median(m)) if len(m) > 20 else float('nan'), int(len(m))


def main():
    if os.path.exists(DST):
        shutil.rmtree(DST)
    for d in ['audio', 'xml_original', 'xml_octave', 'lyrics_csv', 'gt']:
        os.makedirs(f'{DST}/{d}', exist_ok=True)
    rows = []
    vocals_cache = {}
    for song in songs():
        vdir = src_dir(f'{SRC}/wav_vocals/htdemucs', song)
        y, sr = sf.read(os.path.join(vdir, 'vocals.wav'))
        os.makedirs(f'{DST}/audio/{song}', exist_ok=True)
        csvsrc = f'{SRC}/expert_real_csv/{song}.csv'
        lyr = pd.read_csv(csvsrc)
        lyr_out = []
        vm = verse_map(song)
        for tag, xsrc, (a, b), sl in vm:
            tree = ET.parse(xsrc)
            if sl is not None:
                tree = xml_slice(tree, sl)
            write_xml(tree, f'{DST}/xml_original/{song}_verse_{tag}.xml')
            sf.write(f'{DST}/audio/{song}/verse_{tag}.wav', y[int(round(a * sr)):int(round(b * sr))], sr)
            # lyric CSV: line 15 of song 10 split at the 15a/15b lyric boundary
            line = int(re.match(r'\d+', tag).group())
            L = lyr[lyr.Line_No == line].copy()
            if tag in ('15a', '15b'):
                sys.path.insert(0, '/data/hakka/mynoteem_new/hakka/1_check')
                from check_xml_csv_align import get_xml_lyrics      # same counting as the lyric checker
                na = len(get_xml_lyrics(f'{DST}/xml_original/{song}_verse_15a.xml'))
                L = L.iloc[:na] if tag == '15a' else L.iloc[na:]
            L.insert(0, 'Verse', tag)
            lyr_out.append(L)
            # split
            if song == TEST:
                split, reason = 'test', ''
            elif song in EXCL_SONGS:
                split, reason = 'excluded', 'segmentation ambiguous (19 segments / 18 XML)'
            elif song in RANGE and line not in RANGE[song]:
                split, reason = 'excluded', 'audio segmentation / XML no longer match'
            elif song == S10 and tag in S10_PENDING:
                split, reason = 'excluded', 'song-10 remap: waiting for listening confirmation'
            else:
                split, reason = 'train', ''
            rows.append(dict(song=song, verse=tag, split=split, reason=reason, seg_start=a, seg_end=b,
                             dur=b - a, n_notes=int(len(xml_midis(tree))), xml_lyrics=len(xml_lyrics(tree)),
                             csv_chars=len(L)))
        pd.concat(lyr_out).to_csv(f'{DST}/lyrics_csv/{song}.csv', index=False)
    df = pd.DataFrame(rows)
    # val: 2 per training song
    for song, g in df[df.split == 'train'].groupby('song'):
        for t in split_rule(list(g.verse)):
            df.loc[(df.song == song) & (df.verse == t), 'split'] = 'val'
    # octave (per verse, pyin on the vocal clip)
    wavs = [f'{DST}/audio/{r.song}/verse_{r.verse}.wav' for r in df.itertuples()]
    with ProcessPoolExecutor(14) as ex:
        med = list(ex.map(sung_median, wavs))
    json.dump(med, open('/tmp/claude-0/s/680254816043/scratchpad/sung_median.json', 'w'))
    gender = {}
    for song in df.song.unique():
        L = pd.read_csv(f'{DST}/lyrics_csv/{song}.csv', dtype={'Verse': str})
        gcol = 'Gender' if 'Gender' in L.columns else ('F' if 'F' in L.columns else None)   # song 11 header says 'F'
        if gcol:
            gender.update({(song, str(v)): g for v, g in L.groupby('Verse')[gcol].first().items()})
    sh_rows = []
    for r, (m, nv) in zip(df.itertuples(), med):
        tree = ET.parse(f'{DST}/xml_original/{r.song}_verse_{r.verse}.xml')
        xm = float(np.median(xml_midis(tree)))
        k = int(np.round((m - xm) / 12)) if not np.isnan(m) else 0
        write_xml(xml_transpose_octaves(tree, k), f'{DST}/xml_octave/{r.song}_verse_{r.verse}.xml')
        sh_rows.append(dict(song=r.song, verse=r.verse, xml_median_midi=xm, sung_median_midi=m, n_voiced=nv,
                            octave_shift=12 * k, gender=gender.get((r.song, str(r.verse)), '')))
    oc = pd.DataFrame(sh_rows)
    oc.to_csv(f'{DST}/octave_log.csv', index=False)
    df['octave_shift'] = oc.octave_shift.values
    df.to_csv(f'{DST}/manifest.csv', index=False)
    shutil.copytree(f'{SRC}/csv_manual_ground_truth/{TEST}', f'{DST}/gt/{TEST}')
    print(df.groupby('split').size())
    print(oc.groupby(['song', 'octave_shift']).size())


if __name__ == '__main__':
    main()
