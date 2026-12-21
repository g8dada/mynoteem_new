"""Cut verse wavs into per-lyric-syllable clips using framedtw MIDI note times.

MIDI notes (framedtw/framedtw_midi) line up 1:1 with the MusicXML notes parsed by
frame_dtw_align.parse_score_xml. A syllable spans its lyric-bearing note plus the
following lyric-less (melisma) notes. Output:
  hakka/data/wav_per_lyrics/<song>_verse_XX_<idx>_<lyric>.wav
"""
import os, sys, glob
import pretty_midi, soundfile as sf

ROOT = '/data/hakka/mynoteem_new'
sys.path.insert(0, os.path.join(ROOT, 'framedtw'))
from frame_dtw_align import parse_score_xml

SONG = '1_33-2HL-212B勸賭歌'
MIDI_DIR = os.path.join(ROOT, 'framedtw/framedtw_midi')
WAV_DIR = os.path.join(ROOT, 'hakka/data/wav_sentence_first_10_songs', SONG)
XML_DIR = os.path.join(ROOT, 'hakka/data/expert_real_xml')
OUT_DIR = os.path.join(ROOT, 'hakka/data/wav_per_lyrics')
os.makedirs(OUT_DIR, exist_ok=True)

total = 0
for mid in sorted(glob.glob(os.path.join(MIDI_DIR, f'{SONG}_verse_*.mid'))):
    stem = os.path.basename(mid)[:-4]
    verse = stem[len(SONG) + 1:]                      # verse_XX
    notes = pretty_midi.PrettyMIDI(mid).instruments[0].notes
    _, lyrics = parse_score_xml(os.path.join(XML_DIR, f'{stem}.xml'))
    assert len(notes) == len(lyrics), stem
    audio, sr = sf.read(os.path.join(WAV_DIR, f'{verse}.wav'))

    groups = []                                       # [lyric, start, end]
    for n, lyr in zip(notes, lyrics):
        if lyr:
            groups.append([lyr, n.start, n.end])
        elif groups:
            groups[-1][2] = n.end                     # melisma continuation
    for i, (lyr, s, e) in enumerate(groups):
        a, b = int(round(s * sr)), min(int(round(e * sr)), len(audio))
        if b <= a:
            print(f'  skip {stem} #{i} {lyr}: outside audio'); continue
        sf.write(os.path.join(OUT_DIR, f'{SONG}_{verse}_{i:02d}_{lyr}.wav'), audio[a:b], sr)
        total += 1
    print(f'{stem}: {len(groups)} syllables')
print(f'wrote {total} clips -> {OUT_DIR}')
