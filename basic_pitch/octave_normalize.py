"""Octave-normalize a performance MIDI toward a reference score (for alignment).

The zero-shot transcription faithfully follows the SUNG pitch, but the score is
notated ~an octave higher, and the AlignmentTool score-follower matches on exact
MIDI number — so without normalization almost nothing aligns. This shifts the
whole MIDI by a WHOLE NUMBER OF OCTAVES so its pitch median best matches the
score's, preserving the melody while removing the octave convention gap.

Only octave (±12·k) shifts are applied, so note *relationships* and any genuine
semitone transcription errors are left intact for ErrorDetection to find.

Usage:
    python octave_normalize.py in.mid ref_fmt3x.txt out.mid
Prints the applied shift (semitones) to stdout.
"""

import re
import sys
import statistics
import pretty_midi

STEP2SEMI = {'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}


def sitch_to_midi(s):
    m = re.match(r'^([A-G])(b+|#+)?(-?\d+)$', s)
    if not m:
        return None
    step, acc, octv = m.group(1), m.group(2) or '', int(m.group(3))
    return 12 * (int(octv) + 1) + STEP2SEMI[step] + acc.count('#') - acc.count('b')


def score_pitches_from_fmt3x(fmt3x_path):
    pitches = []
    with open(fmt3x_path) as f:
        for ln in f:
            if ln.startswith('//'):
                continue
            c = ln.rstrip('\n').split('\t')
            if len(c) > 9 and c[6] == 'chord':
                mp = sitch_to_midi(c[9])
                if mp is not None:
                    pitches.append(mp)
    return pitches


def main():
    midi_in, fmt3x, midi_out = sys.argv[1], sys.argv[2], sys.argv[3]
    pm = pretty_midi.PrettyMIDI(midi_in)
    perf = [n.pitch for inst in pm.instruments for n in inst.notes]
    score = score_pitches_from_fmt3x(fmt3x)

    shift = 0
    if perf and score:
        diff = statistics.median(score) - statistics.median(perf)
        shift = int(round(diff / 12.0)) * 12   # nearest whole octave

    if shift != 0:
        for inst in pm.instruments:
            for n in inst.notes:
                n.pitch = int(min(127, max(0, n.pitch + shift)))
    pm.write(midi_out)
    print(shift)


if __name__ == '__main__':
    main()
