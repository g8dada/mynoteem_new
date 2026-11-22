"""Task 1 — Zero-shot transcription of Hakka singing wavs to MIDI.

Runs the pre-trained AST backbone (EffNetb0 + AMTAdapter, no EM fine-tuning) on
every wav in a song folder and writes one MIDI per verse.

Pipeline (kept byte-for-byte compatible with test_mirst_zeroshot.py so the model
sees exactly the distribution it was trained/eval'd on):
  wav (44.1kHz stereo)  -> mono -> resample to 16kHz (SAMPLE_RATE, the canonical base)
  -> peak-normalize -> resample 16k->44.1k -> CQT -> AMTAdapter
  -> monophonic onset/offset/frame decode -> notes -> pretty_midi .mid

Because the model was trained/eval'd on short (<=15s) clips, each wav is decoded
in 20s windows advanced by a 15s hop; only onsets in the first 15s of each window
are kept (final window keeps all), so the 5s tail just lets boundary notes finish.

INPUTS ARE READ-ONLY. The script never writes to the wav directory.

Usage:
    python hakka_zeroshot.py [--limit N]

Outputs:
    hakka_zeroshot_midi/<SONG>_verse_NN.mid   (stem matches the MusicXML score)
"""

import argparse
import os
import sys
from collections import Counter

import librosa
import numpy as np
import pretty_midi
import soundfile
import torch
from tqdm import tqdm

# Repo imports (onsets_and_frames lives at the mynoteem_new root).
REPO_ROOT = '/data/hakka/mynoteem_new'
sys.path.insert(0, REPO_ROOT)
from onsets_and_frames.constants import HOP_LENGTH, MIN_MIDI, SAMPLE_RATE
from onsets_and_frames.ast_model import EffNetb0
from onsets_and_frames.transcriber import AMTAdapter
from onsets_and_frames.utils import get_peaks

# ---------------------------------------------------------------------------
# Paths / config
# ---------------------------------------------------------------------------
SONG       = '1_33-2HL-212B勸賭歌'
AUDIO_DIR  = f'/data/hakka/data_prep/wav_sentence/{SONG}'
MODEL_PATH = '/data/hakka/singing_transcription_ICASSP2021/AST/models/1005_e_4'
OUT_MIDI_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'hakka_zeroshot_midi')

# Decode thresholds — identical to test_mirst_zeroshot.py.
ONSET_THRESHOLD  = 0.05
OFFSET_THRESHOLD = 0.5
MIN_NOTE_FRAMES  = 3

# Windowing (model is trained on short clips; decode in overlapping windows).
WINDOW_SEC = 20.0   # audio fed to the model per window
HOP_SEC    = 15.0   # advance between windows; onsets kept only within [0, HOP_SEC)

MIDI_VELOCITY = 100


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def load_model():
    backbone = EffNetb0()
    backbone.load_state_dict(
        torch.load(MODEL_PATH, map_location='cpu', weights_only=False),
        strict=False,
    )
    return AMTAdapter(backbone).cuda().eval()


def predict_window(model, audio_16k):
    """Run the model on one mono 16kHz float window -> (onset, offset, frame) np arrays.

    Mirrors test_mirst_zeroshot.predict_segment but takes an in-memory array
    instead of reading a file (so the raw wavs are never modified)."""
    # Peak-normalize (matches training pipeline: librosa.util.normalize).
    audio_np = np.asarray(audio_16k, dtype=np.float32)
    peak = np.max(np.abs(audio_np))
    if peak > 0:
        audio_np = audio_np / peak

    audio_44k = librosa.resample(audio_np, orig_sr=SAMPLE_RATE, target_sr=44100)
    cqt_mag = np.abs(librosa.cqt(
        audio_44k, sr=44100, hop_length=1024,
        fmin=librosa.midi_to_hz(36), n_bins=168, bins_per_octave=24,
    ))
    cqt = torch.from_numpy(cqt_mag).float()

    # audio_f is only used for its length (T_mel) when cqt is provided.
    audio_f = torch.from_numpy(audio_np).float()

    with torch.no_grad():
        onset_pred, offset_pred, _, frame_pred, _ = model(
            audio_f.unsqueeze(0).cuda(),
            cqt=cqt.unsqueeze(0).cuda(),
        )

    onset_np  = onset_pred.squeeze(0).cpu().numpy()
    offset_np = offset_pred.squeeze(0).cpu().numpy()
    frame_np  = frame_pred.squeeze(0).cpu().numpy()
    return onset_np, offset_np, frame_np


def extract_notes(onset_np, offset_np, frame_np, keep_all):
    """Monophonic decode -> [[onset_s, offset_s, midi], ...] (window-relative seconds).

    Identical decoding logic to test_mirst_zeroshot.extract_notes; `keep_all`
    replaces `is_last_seg` (True = keep notes across the whole window; False =
    only keep onsets within the first HOP_SEC)."""
    onset_global = onset_np.max(axis=1)
    peaks_1d = get_peaks(torch.from_numpy(onset_global[:, None]), win_size=3)[:, 0].numpy()

    onset_active = (onset_global * peaks_1d) > ONSET_THRESHOLD
    offset_sig   = offset_np[:, 0] > OFFSET_THRESHOLD

    T   = onset_np.shape[0]
    fps = SAMPLE_RATE / HOP_LENGTH                       # 31.25 fps
    primary_end = T if keep_all else int(HOP_SEC * fps)

    notes       = []
    cur_onset   = None
    pitch_votes = []

    def _flush(end_frame):
        if cur_onset is None or end_frame - cur_onset < MIN_NOTE_FRAMES or not pitch_votes:
            return
        best = Counter(pitch_votes).most_common(1)[0][0]
        notes.append([round(cur_onset / fps, 6), round(end_frame / fps, 6), best + MIN_MIDI])

    for t in range(min(primary_end, T)):
        if onset_active[t]:
            _flush(t)
            cur_onset   = t
            pitch_votes = [int(np.argmax(frame_np[t]))]
        elif offset_sig[t]:
            _flush(t)
            cur_onset   = None
            pitch_votes = []
        else:
            if cur_onset is not None:
                pitch_votes.append(int(np.argmax(frame_np[t])))

    _flush(min(primary_end, T))
    notes.sort()
    return notes


# ---------------------------------------------------------------------------
# Per-wav transcription
# ---------------------------------------------------------------------------

def load_wav_16k_mono(wav_path):
    """Read a wav read-only and return a mono 16kHz float32 array."""
    audio, sr = soundfile.read(wav_path, dtype='float32')
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE)
    return audio.astype(np.float32)


def transcribe_wav(model, wav_path):
    """Return absolute-time notes [[onset_s, offset_s, midi], ...] for a full wav."""
    audio = load_wav_16k_mono(wav_path)
    dur = len(audio) / SAMPLE_RATE
    win = int(WINDOW_SEC * SAMPLE_RATE)
    hop = int(HOP_SEC * SAMPLE_RATE)

    all_notes = []
    start = 0
    while start < len(audio):
        chunk = audio[start:start + win]
        is_last = (start + win) >= len(audio)   # this window already reaches the end
        onset_np, offset_np, frame_np = predict_window(model, chunk)
        rel = extract_notes(onset_np, offset_np, frame_np, keep_all=is_last)
        off = start / SAMPLE_RATE
        for o, f, m in rel:
            all_notes.append([round(o + off, 6), round(f + off, 6), m])
        if is_last:
            break
        start += hop

    all_notes.sort()
    return all_notes, dur


def notes_to_midi(notes, out_path):
    pm = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(program=0, name='zeroshot_vocal')
    for onset_s, offset_s, midi in notes:
        end = max(offset_s, onset_s + 1e-3)
        inst.notes.append(pretty_midi.Note(
            velocity=MIDI_VELOCITY, pitch=int(midi), start=float(onset_s), end=float(end)))
    pm.instruments.append(inst)
    pm.write(out_path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--limit', type=int, default=None,
                        help='Process only the first N wavs (quick test).')
    args = parser.parse_args()

    os.makedirs(OUT_MIDI_DIR, exist_ok=True)

    wavs = sorted(f for f in os.listdir(AUDIO_DIR) if f.lower().endswith('.wav'))
    if args.limit:
        wavs = wavs[:args.limit]
    print(f'Loading model from {MODEL_PATH} ...')
    model = load_model()
    print(f'Transcribing {len(wavs)} wavs from {AUDIO_DIR}')

    for wav in tqdm(wavs, desc='wavs'):
        wav_path = os.path.join(AUDIO_DIR, wav)
        stem = f'{SONG}_{os.path.splitext(wav)[0]}'   # -> 1_..._verse_NN (matches the XML)
        notes, dur = transcribe_wav(model, wav_path)
        out_path = os.path.join(OUT_MIDI_DIR, f'{stem}.mid')
        notes_to_midi(notes, out_path)
        tqdm.write(f'  {wav}  ({dur:4.1f}s)  ->  {os.path.basename(out_path)}  [{len(notes)} notes]')

    print(f'\nDone. MIDIs in: {OUT_MIDI_DIR}')


if __name__ == '__main__':
    main()
