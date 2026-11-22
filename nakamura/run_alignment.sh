#! /bin/bash
# Task 4 — XML(score) <-> MIDI(zero-shot) alignment for every "1_" verse.
#
# This reproduces the stock AlignmentTool/MusicXMLToMIDIAlign.sh pipeline, but:
#   * drives the compiled Programs/* directly with explicit paths,
#   * stages a COPY of each raw XML + MIDI into huan/hakka_alignment/ and works
#     only on those copies, so the raw score XML and the MIDI dir stay untouched,
#   * leaves every per-verse output in huan/hakka_alignment/.
#
# Reference (score) = data_prep/xml_noteem/1_..._verse_NN.xml  (READ-ONLY, copied)
# Performance (MIDI) = huan/hakka_zeroshot_midi/1_..._verse_NN.mid (READ-ONLY, copied)
#
# Usage:  bash run_alignment.sh
set -e

HERE="$(cd "$(dirname "$0")" && pwd)"
TOOL="$(cd "$HERE/../../AlignmentTool" && pwd)"   # sibling /data/hakka/AlignmentTool
PROG="$TOOL/Programs"
XML_DIR="/data/hakka/data_prep/xml_noteem"
MIDI_DIR="$HERE/hakka_zeroshot_midi"
WORK="$HERE/hakka_alignment"

SEC_PER_QN=1.0                              # initial tempo guess (= MusicXMLToMIDIAlign.sh)

mkdir -p "$WORK"

for mid in "$MIDI_DIR"/1_*.mid; do
    stem="$(basename "$mid" .mid)"          # 1_..._verse_NN
    xml="$XML_DIR/$stem.xml"
    if [ ! -f "$xml" ]; then
        echo "SKIP $stem : no matching XML"
        continue
    fi

    # Stage read-only copies into the work dir (raw sources never modified).
    cp -f "$xml" "$WORK/$stem.xml"

    # 1. Score XML -> HMM + fmt3x (reference model). Needed before normalization.
    "$PROG/MusicXMLToHMM"   "$WORK/$stem.xml" "$WORK/${stem}_hmm.txt"
    "$PROG/MusicXMLToFmt3x" "$WORK/$stem.xml" "$WORK/${stem}_fmt3x.txt"

    # 2. Octave-normalize the zero-shot MIDI toward the score (whole octaves only),
    #    writing the shifted copy into the work dir. Raw MIDI dir stays untouched.
    shift=$(python octave_normalize.py "$mid" "$WORK/${stem}_fmt3x.txt" "$WORK/$stem.mid")
    echo "  octave shift applied: ${shift} semitones"

    # 3. MIDI performance -> spelled piano roll (spr).
    "$PROG/midi2pianoroll" 0 "$WORK/$stem"

    # 4. Score-follow the performance through the score HMM -> first-pass match.
    "$PROG/ScorePerfmMatcher" "$WORK/${stem}_hmm.txt" "$WORK/${stem}_spr.txt" \
                              "$WORK/${stem}_pre_match.txt" "$SEC_PER_QN"

    # 5. Detect performance errors (pitch errors / extra / missing notes).
    "$PROG/ErrorDetection" "$WORK/${stem}_fmt3x.txt" "$WORK/${stem}_hmm.txt" \
                           "$WORK/${stem}_pre_match.txt" "$WORK/${stem}_err_match.txt" 0

    # 6. Re-align the flagged regions with the merged-output HMM -> final match.
    "$PROG/RealignmentMOHMM" "$WORK/${stem}_fmt3x.txt" "$WORK/${stem}_hmm.txt" \
                             "$WORK/${stem}_err_match.txt" "$WORK/${stem}_match.txt" 0.3

    # Tidy intermediates, keep the final *_match.txt (+ fmt3x/hmm/spr for reference).
    rm -f "$WORK/${stem}_pre_match.txt" "$WORK/${stem}_err_match.txt"

    nmatch=$(grep -vc '^//' "$WORK/${stem}_match.txt" || true)
    echo "OK  $stem  ->  ${stem}_match.txt  ($nmatch performance events)"
done

echo
echo "Done. Alignment outputs in: $WORK"
