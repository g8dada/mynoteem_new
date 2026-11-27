"""Frame-level DTW alignment (option A, standalone prototype).

Implements the professor's idea: instead of decoding the audio into notes and
aligning note-sequences (brittle), align the SCORE directly against basic-pitch's
frame-level pitch posteriorgram.

Pipeline per verse:
  audio posteriorgram  basic-pitch 'note' map (T,88) @86fps
  score                MusicXML parsed directly with music21 (tick,dur,pitch,lyric)
  -> fold both to 12-bin CHROMA (octave-invariant: kills the octave offset for free)
  -> cost = 1 - cosine(audio_chroma, score_chroma)   (T_audio x T_score)
  -> librosa.sequence.dtw -> monotonic warp path
  -> map each score note's onset/offset (score-time) to audio-seconds
  => aligned score (pseudo-label), written as MIDI, plus a diagnostic figure.

No note decoding on the audio side, so melismas are a smear the path glides over
and octave errors are removed by the chroma folding.

Two modes:
  * NEW (self-contained, one dir in -> one run out): pass --audio-root and --xml-dir.
    basic-pitch transcribes each wav HERE (posteriorgram + note events), the score is
    read straight from the MusicXML (no fmt3x conversion step), and everything for the
    run lands under runs/<run>/ so a second dataset never clobbers the first.
  * LEGACY (the original prototype): no --audio-root/--xml-dir -> read precomputed
    basic_pitch_frames/*.npz + hakka_alignment/*_fmt3x.txt, write to the flat dirs.

Usage:
    # new, per-dataset run:
    python frame_dtw_align.py --run 261127_expert_real_10songs \
        --audio-root hakka/data/wav_sentence_first_10_songs \
        --xml-dir   hakka/data/expert_real_xml [--limit N] [--force]
    # legacy prototype (unchanged):
    python frame_dtw_align.py [--limit N]

Outputs (new mode, all under framedtw/runs/<run>/):
    framedtw_midi/<stem>.mid   score retimed to the audio by frame-level DTW
    framedtw_viz/<stem>.png    posteriorgram + aligned score + DTW path
    frames/<stem>.npz          cached basic-pitch posteriorgram (skip re-infer with it present)
    bp_notes/<stem>.json       basic-pitch note events (the estimate the eval scores against)
    manifest.json              input dirs + settings for this run
"""

import argparse
import glob
import json
import os
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import librosa
import pretty_midi

import sys
sys.path.insert(0, '/data/hakka/mynoteem_new/basic_pitch')
from viz_common import setup_cjk_font
setup_cjk_font()

BP_DIR     = '/data/hakka/mynoteem_new/basic_pitch'
FRAMES_DIR = os.path.join(BP_DIR, 'basic_pitch_frames')   # legacy input
SCORE_DIR  = os.path.join(BP_DIR, 'hakka_alignment')      # legacy input: *_fmt3x.txt
HERE       = os.path.dirname(os.path.abspath(__file__))
RUNS_ROOT  = os.path.join(HERE, 'runs')

# basic-pitch lives as a sibling repo (not pip-installed); put it on the path.
BASIC_PITCH_REPO = '/data/hakka/basic-pitch'
sys.path.insert(0, BASIC_PITCH_REPO)
ONNX_MODEL = os.path.join(BASIC_PITCH_REPO, 'basic_pitch/saved_models/icassp_2022/nmp.onnx')

FPS      = 86          # basic-pitch ANNOTATIONS_FPS
NOTE_B0  = 21          # note-map bin 0 = MIDI 21 (A0)
STEP2SEMI = {'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}
_NOTE_RE  = re.compile(r'^([A-G])(b+|#+)?(-?\d+)$')
_VERSE_RE = re.compile(r'_verse_\d+$')


# ---------------------------------------------------------------- score (xml) --
def sitch_to_midi(s):
    m = _NOTE_RE.match(s)
    if not m:
        return None
    step, acc, octv = m.group(1), m.group(2) or '', int(m.group(3))
    return 12 * (octv + 1) + STEP2SEMI[step] + acc.count('#') - acc.count('b')


def parse_fmt3x(path):
    """LEGACY: [(onset_tick, dur_ticks, midi_pitch), ...] from a Nakamura fmt3x file."""
    notes = []
    for ln in open(path):
        if ln.startswith('//'):
            continue
        c = ln.rstrip('\n').split('\t')
        if len(c) < 8 or not c[0].lstrip('-').isdigit() or c[6] != 'chord':
            continue
        tick, dur = int(c[0]), int(c[7])
        pit = next((sitch_to_midi(t) for t in c if _NOTE_RE.match(t)), None)
        if pit is not None:
            notes.append((tick, dur, pit))
    return notes


# One quarter note = this many "ticks". Arbitrary (the DTW layout normalizes by
# tick_max), but 480 matches the fmt3x PPQ so the two paths are numerically identical.
PPQ = 480


def parse_score_xml(xml_path):
    """MusicXML -> ([(onset_tick, dur_ticks, midi_pitch), ...], [lyric|None, ...]).

    Ties stripped and grace notes skipped so notes line up 1:1 with the lyrics, exactly
    as the old fmt3x + parse_lyrics_ordered pair did (verified note-for-note on the one
    song that had both). Chords take the top pitch. Replaces the fmt3x conversion step."""
    import music21
    s = music21.converter.parse(xml_path).stripTies()
    notes, lyrics = [], []
    for n in s.flatten().notes:
        if n.duration.isGrace:
            continue
        tick = int(round(float(n.offset) * PPQ))
        dur  = int(round(float(n.duration.quarterLength) * PPQ))
        notes.append((tick, dur, n.pitches[-1].midi))
        lyrics.append(n.lyric or None)
    return notes, lyrics


# ------------------------------------------------------------ audio (basic-pitch) --
_BP_MODEL = None


def _get_bp_model():
    global _BP_MODEL
    if _BP_MODEL is None:
        from basic_pitch.inference import Model
        print(f'Loading basic-pitch (ONNX) from {ONNX_MODEL}')
        _BP_MODEL = Model(ONNX_MODEL)
    return _BP_MODEL


def transcribe(wav_path, onset_threshold=0.5, frame_threshold=0.3,
               min_note_ms=58.0, max_freq=900.0):
    """Run basic-pitch on a wav -> (note posteriorgram (T,88), est_notes [(on,off,pit)]).

    est_notes is basic-pitch's decoded note-level transcription — the estimate the eval
    scores the frame-DTW warped score against (so the eval needs no external _match.txt)."""
    from basic_pitch.inference import predict
    model_output, _midi, note_events = predict(
        wav_path, _get_bp_model(),
        onset_threshold=onset_threshold, frame_threshold=frame_threshold,
        minimum_note_length=min_note_ms, maximum_frequency=max_freq)
    note = model_output['note']                                  # (T, 88)
    est = sorted((float(s), float(e), int(p)) for s, e, p, *_ in note_events)
    return note, est


# ------------------------------------------------------------------- alignment --
def to_chroma(pitch_map, base_midi):
    """(T, n_bins) semitone map -> (T, 12) L2-normalized chroma (octave-folded)."""
    T, n = pitch_map.shape
    ch = np.zeros((T, 12), dtype=np.float32)
    for i in range(n):
        ch[:, (base_midi + i) % 12] = np.maximum(ch[:, (base_midi + i) % 12], pitch_map[:, i])
    ch /= (np.linalg.norm(ch, axis=1, keepdims=True) + 1e-9)
    return ch


def render_score_chroma(notes, T):
    """Score -> (T, 12) chroma template, tick laid out linearly over T frames.
    Returns (chroma, tick_max) so note frames can be computed consistently."""
    tick_max = max(t + d for t, d, _ in notes)
    S = np.zeros((T, 12), dtype=np.float32)
    for tick, dur, pit in notes:
        f0 = int(tick / tick_max * (T - 1))
        f1 = int((tick + dur) / tick_max * (T - 1))
        S[f0:max(f1, f0) + 1, pit % 12] = 1.0
    S /= (np.linalg.norm(S, axis=1, keepdims=True) + 1e-9)
    return S, tick_max


def align(note, notes):
    """note: (T,88) posteriorgram, notes: [(tick,dur,pit)] -> (aligned, wp, T)."""
    T = note.shape[0]
    A = to_chroma(note, NOTE_B0)                     # audio chroma (T,12)
    S, tick_max = render_score_chroma(notes, T)      # score chroma (T,12)

    C = 1.0 - A @ S.T                                # cost (T_audio, T_score)
    _, wp = librosa.sequence.dtw(C=C)                # wp: (K,2) [audio_frame, score_frame], reversed
    wp = wp[::-1]

    # score_frame -> mean audio_frame
    s2a = {}
    for ai, sj in wp:
        s2a.setdefault(int(sj), []).append(int(ai))
    sf_sorted = np.array(sorted(s2a))
    af_mean   = np.array([np.mean(s2a[k]) for k in sf_sorted])

    def score_tick_to_sec(tk):
        sf = tk / tick_max * (T - 1)
        af = np.interp(sf, sf_sorted, af_mean)
        return af / FPS

    aligned = []
    for tick, dur, pit in notes:
        on = score_tick_to_sec(tick)
        off = max(score_tick_to_sec(tick + dur), on + 1e-3)
        aligned.append((on, off, pit))
    return aligned, wp, T


def write_midi(aligned, path):
    pm = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(program=0, name='framedtw_aligned_score')
    for on, off, pit in aligned:
        inst.notes.append(pretty_midi.Note(velocity=100, pitch=int(pit), start=float(on), end=float(off)))
    pm.instruments.append(inst)
    pm.write(path)


def visualize(stem, aligned, note, wp, T, lyrics, out_path):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 9),
                                   gridspec_kw=dict(height_ratios=[2, 1], hspace=0.25))
    fig.suptitle(f'{stem} — frame-level DTW alignment (score chroma → basic-pitch posteriorgram)',
                 fontweight='bold', fontsize=12)

    # Panel 1: posteriorgram + aligned score (score shifted -12 into the sung octave to overlay)
    extent = [0, T / FPS, NOTE_B0, NOTE_B0 + note.shape[1]]
    ax1.imshow(note.T, origin='lower', aspect='auto', extent=extent,
               cmap='magma', vmin=0, vmax=max(0.3, note.max()))
    for i, (on, off, pit) in enumerate(aligned):
        w = max(off - on, 0.05)
        ax1.add_patch(plt.Rectangle((on, pit - 12 - 0.5), w, 1.0,
                                    fill=False, edgecolor='#39d0ff', linewidth=1.3))
        lyr = lyrics[i] if i < len(lyrics) else None
        if lyr:
            ax1.text(on + w / 2, pit - 12 + 0.6, lyr, fontsize=7, ha='center',
                     va='bottom', color='white', clip_on=True)
    allp = [p - 12 for _, _, p in aligned]
    if allp:
        ax1.set_ylim(min(allp) - 3, max(allp) + 3)
    ax1.set_xlim(0, T / FPS)
    ax1.set_ylabel('MIDI pitch')
    ax1.set_title('basic-pitch posteriorgram (heat) + DTW-aligned score notes (cyan, shifted to sung octave)',
                  fontsize=9, loc='left')

    # Panel 2: DTW warp path (audio time vs score position)
    ax2.plot(wp[:, 0] / FPS, wp[:, 1] / (T - 1), color='#2ca02c', linewidth=1.5)
    ax2.plot([0, T / FPS], [0, 1], color='grey', linestyle='--', linewidth=0.8,
             label='constant-tempo diagonal')
    ax2.set_xlim(0, T / FPS); ax2.set_ylim(0, 1)
    ax2.set_xlabel('audio time (s)'); ax2.set_ylabel('score position (fraction)')
    ax2.set_title('DTW warp path — smooth & monotonic = stable alignment; jumps = trouble',
                  fontsize=9, loc='left')
    ax2.legend(fontsize=8, loc='lower right'); ax2.grid(alpha=0.25)

    plt.savefig(out_path, dpi=110, bbox_inches='tight')
    plt.close(fig)


# ---------------------------------------------------------- run-mode plumbing --
def stem_to_wav(audio_root, stem):
    """<stem> = <SONG>_verse_NN  ->  <audio_root>/<SONG>/verse_NN.wav."""
    song = _VERSE_RE.sub('', stem)
    verse = stem[len(song) + 1:]
    return os.path.join(audio_root, song, f'{verse}.wav')


def discover_stems(audio_root, xml_dir):
    """Every verse that has BOTH a wav and a MusicXML, by stem, sorted."""
    stems = []
    for wav in glob.glob(os.path.join(audio_root, '*', '*.wav')):
        song = os.path.basename(os.path.dirname(wav))
        verse = os.path.splitext(os.path.basename(wav))[0]
        stem = f'{song}_{verse}'
        if os.path.isfile(os.path.join(xml_dir, f'{stem}.xml')):
            stems.append(stem)
    return sorted(stems)


def run_new(args):
    audio_root = os.path.abspath(args.audio_root)
    xml_dir    = os.path.abspath(args.xml_dir)
    run_name   = args.run or os.path.basename(audio_root.rstrip('/'))
    run_dir    = os.path.join(RUNS_ROOT, run_name)
    out_midi   = os.path.join(run_dir, 'framedtw_midi')
    out_viz    = os.path.join(run_dir, 'framedtw_viz')
    frames_dir = os.path.join(run_dir, 'frames')
    bpnote_dir = os.path.join(run_dir, 'bp_notes')
    for d in (out_midi, out_viz, frames_dir, bpnote_dir):
        os.makedirs(d, exist_ok=True)

    stems = discover_stems(audio_root, xml_dir)
    if args.limit:
        stems = stems[:args.limit]
    print(f'Run "{run_name}": {len(stems)} verses (wav+xml) -> {run_dir}')

    for stem in stems:
        npz_path = os.path.join(frames_dir, f'{stem}.npz')
        bp_path  = os.path.join(bpnote_dir, f'{stem}.json')
        if os.path.isfile(npz_path) and os.path.isfile(bp_path) and not args.force:
            note = np.load(npz_path)['note']
            est = json.load(open(bp_path))
        else:
            note, est = transcribe(
                stem_to_wav(audio_root, stem),
                onset_threshold=args.onset_threshold, frame_threshold=args.frame_threshold,
                min_note_ms=args.min_note_ms, max_freq=args.max_freq)
            np.savez_compressed(npz_path, note=note)
            json.dump(est, open(bp_path, 'w'))

        notes, lyrics = parse_score_xml(os.path.join(xml_dir, f'{stem}.xml'))
        aligned, wp, T = align(note, notes)
        write_midi(aligned, os.path.join(out_midi, f'{stem}.mid'))
        visualize(stem, aligned, note, wp, T, lyrics, os.path.join(out_viz, f'{stem}.png'))
        print(f'  {stem}  [{len(aligned)} score notes placed, {len(est)} bp notes]')

    manifest = {
        'run': run_name, 'audio_root': audio_root, 'xml_dir': xml_dir,
        'n_verses': len(stems), 'fps': FPS,
        'basic_pitch': {'onset_threshold': args.onset_threshold,
                        'frame_threshold': args.frame_threshold,
                        'min_note_ms': args.min_note_ms, 'max_freq': args.max_freq},
        'outputs': {'framedtw_midi': out_midi, 'framedtw_viz': out_viz,
                    'frames': frames_dir, 'bp_notes': bpnote_dir},
    }
    with open(os.path.join(run_dir, 'manifest.json'), 'w') as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f'\nDone. Run dir: {run_dir}\n  MIDI: {out_midi}\n  viz : {out_viz}')


def run_legacy(args):
    """The original prototype: precomputed npz + fmt3x -> flat framedtw_midi/ framedtw_viz/."""
    out_midi = os.path.join(HERE, 'framedtw_midi')
    out_viz  = os.path.join(HERE, 'framedtw_viz')
    os.makedirs(out_midi, exist_ok=True)
    os.makedirs(out_viz, exist_ok=True)

    stems = sorted(os.path.basename(f)[:-4] for f in glob.glob(os.path.join(FRAMES_DIR, '*.npz')))
    if args.limit:
        stems = stems[:args.limit]
    print(f'Frame-level DTW aligning {len(stems)} verses [legacy mode]')
    for stem in stems:
        note = np.load(os.path.join(FRAMES_DIR, f'{stem}.npz'))['note']
        notes = parse_fmt3x(os.path.join(SCORE_DIR, f'{stem}_fmt3x.txt'))
        xml = os.path.join(SCORE_DIR, f'{stem}.xml')
        _, lyrics = parse_score_xml(xml) if os.path.isfile(xml) else (None, [])
        aligned, wp, T = align(note, notes)
        write_midi(aligned, os.path.join(out_midi, f'{stem}.mid'))
        visualize(stem, aligned, note, wp, T, lyrics, os.path.join(out_viz, f'{stem}.png'))
        print(f'  {stem}  [{len(aligned)} score notes placed]')
    print(f'\nDone. MIDI in {out_midi}\n      viz  in {out_viz}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default=None,
                    help='Run name -> outputs under framedtw/runs/<run>/. '
                         'Defaults to the audio-root dir name.')
    ap.add_argument('--audio-root', default=None,
                    help='Dir of <SONG>/<verse>.wav. Triggers new self-contained mode '
                         '(basic-pitch transcription + direct xml score).')
    ap.add_argument('--xml-dir', default=None, help='Dir of <stem>.xml MusicXML scores.')
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--force', action='store_true', help='Re-run basic-pitch even if cached npz exists.')
    ap.add_argument('--onset-threshold', type=float, default=0.5)
    ap.add_argument('--frame-threshold', type=float, default=0.3)
    ap.add_argument('--min-note-ms', type=float, default=58.0)
    ap.add_argument('--max-freq', type=float, default=900.0)
    args = ap.parse_args()

    if args.audio_root or args.xml_dir:
        if not (args.audio_root and args.xml_dir):
            ap.error('--audio-root and --xml-dir must be given together (new mode).')
        run_new(args)
    else:
        run_legacy(args)


if __name__ == '__main__':
    main()
