"""Task 4 (viz) — Figure-1-style alignment visualization.

Reproduces the spirit of Fig. 1 in Nakamura et al. (ISMIR 2017): two stacked
piano rolls sharing a time axis — the REFERENCE score (top) and the ALIGNED
performance (bottom) — with matched note pairs joined by connecting lines, so
the warp and the detected errors are visible at a glance.

Reads the per-verse outputs produced by run_alignment.sh (which already applies
octave normalization):
    hakka_alignment/<stem>_match.txt    (performance notes + their matched score ID / error flag)
    hakka_alignment/<stem>_fmt3x.txt    (reference score notes: tick, pitch, ID)

Colour / marker key:
    green  connector + bar  : matched, correct pitch        (errorInd 0)
    orange connector + bar  : matched, pitch error          (errorInd 1)
    red    bar (perf only)  : extra / inserted note         (scoreID '*')
    purple bar (score only) : missing / deleted score note  (//Missing)

The reference score notes are annotated with their lyric (Hakka characters),
read from the staged MusicXML copy.

Score notes are placed on the shared performance-time axis via a robust linear
fit score_tick -> perf_seconds estimated from the matched pairs, so a good
alignment yields near-vertical connectors; slanted/crossing lines flag trouble.

INPUTS ARE READ-ONLY.

Usage:
    python hakka_alignment_viz.py [--limit N]

Outputs:
    hakka_alignment_viz/<stem>.png
"""

import argparse
import glob
import os
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch, Patch
import numpy as np

from viz_common import setup_cjk_font
setup_cjk_font()

HERE      = os.path.dirname(os.path.abspath(__file__))
ALIGN_DIR = os.path.join(HERE, 'hakka_alignment')
OUT_DIR   = os.path.join(HERE, 'hakka_alignment_viz')

C_MISSING = '#9467bd'   # solid purple — clearly visible missing/deleted score note

STEP2SEMI = {'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}
_NOTE_RE  = re.compile(r'^([A-G])(b+|#+)?(-?\d+)$')
_ID_RE    = re.compile(r'^P\S*-\d+-\d+$')


def sitch_to_midi(s):
    m = _NOTE_RE.match(s)
    if not m:
        return None
    step, acc, octv = m.group(1), m.group(2) or '', int(m.group(3))
    return 12 * (octv + 1) + STEP2SEMI[step] + acc.count('#') - acc.count('b')


def parse_fmt3x(path):
    """Ordered list of pitched score notes: [{'id','tick','dur','pit'}, ...].

    In score order (file order). `dur` is the note length in ticks, so the
    reference score can be laid out by its own note durations."""
    notes = []
    with open(path) as f:
        for ln in f:
            if ln.startswith('//'):
                continue
            toks = ln.rstrip('\n').split('\t')
            if len(toks) < 8 or not toks[0].lstrip('-').isdigit() or toks[6] != 'chord':
                continue
            tick, dur = int(toks[0]), int(toks[7])
            pitches = [sitch_to_midi(t) for t in toks if _NOTE_RE.match(t)]
            ids     = [t for t in toks if _ID_RE.match(t)]
            for pid, pit in zip(ids, pitches):
                if pit is not None:
                    notes.append({'id': pid, 'tick': tick, 'dur': dur, 'pit': pit})
    return notes


def get_tpqn(fmt3x_path):
    with open(fmt3x_path) as f:
        for ln in f:
            if ln.startswith('//TPQN:'):
                return int(ln.split(':')[1])
    return 10080


def parse_lyrics_ordered(xml_path):
    """Lyrics in score order (one entry per distinct note, None if no lyric).

    Ties are stripped and grace notes skipped so the list lines up 1:1 by index
    with parse_fmt3x's notes (verified: exact count + pitch agreement on all
    verses). Keying lyrics by (tick,pitch) is unreliable — music21's offset and
    the AlignmentTool's fmt3x tick diverge in the 2nd half of each verse."""
    if not os.path.isfile(xml_path):
        return []
    try:
        import music21
        s = music21.converter.parse(xml_path).stripTies()
        out = []
        for n in s.flatten().notes:
            if n.duration.isGrace:
                continue
            out.append(n.lyric or None)
        return out
    except Exception:
        return []


def parse_match(path):
    """Return (perf_events, missing_ids).

    perf_events: list of dicts {ontime, offtime, pitch, score_tick, score_id, err}
    missing_ids: list of scoreID strings (deleted score notes)."""
    perf, missing = [], []
    with open(path) as f:
        for ln in f:
            if ln.startswith('//Missing'):
                missing.append(ln.split()[-1])
                continue
            if ln.startswith('/'):
                continue
            c = ln.split()
            if len(c) < 11:
                continue
            pit = sitch_to_midi(c[3])
            if pit is None:
                continue
            perf.append(dict(
                ontime=float(c[1]), offtime=float(c[2]), pitch=pit,
                score_tick=int(c[8]) if c[8].lstrip('-').isdigit() else -1,
                score_id=c[9], err=c[10]))
    return perf, missing


COL = {'0': '#2ca02c', '1': '#ff7f0e'}   # correct=green, pitch-error=orange


def visualize(stem, match_path, fmt3x_path, out_path):
    score = parse_fmt3x(fmt3x_path)                      # ordered [{'id','tick','dur','pit'}]
    perf, missing = parse_match(match_path)
    lyrics = parse_lyrics_ordered(os.path.join(ALIGN_DIR, f'{stem}.xml'))
    # order-based lyric attach (counts + pitches verified to agree across verses)
    for i, note in enumerate(score):
        note['lyric'] = lyrics[i] if i < len(lyrics) else None
    id2score = {n['id']: n for n in score}

    # Reference laid out in SCORE-TIME: map the score's own tick range linearly onto
    # the audio's time span, so note positions/widths follow the XML note durations
    # (uniform, temporally correct) and are INDEPENDENT of alignment quality.
    perf_on = [p['ontime'] for p in perf]
    t_lo = min(perf_on) if perf_on else 0.0
    t_hi = max((p['offtime'] for p in perf), default=1.0)
    if score:
        tick_lo = min(n['tick'] for n in score)
        tick_hi = max(n['tick'] + n['dur'] for n in score)
    else:
        tick_lo, tick_hi = 0, 1
    span = max(tick_hi - tick_lo, 1)
    def score_sec(tk):
        return t_lo + (tk - tick_lo) / span * (t_hi - t_lo)

    n_match = sum(1 for p in perf if p['score_id'] != '*')
    n_corr  = sum(1 for p in perf if p['err'] == '0' and p['score_id'] != '*')
    n_perr  = sum(1 for p in perf if p['err'] == '1' and p['score_id'] != '*')
    n_extra = sum(1 for p in perf if p['score_id'] == '*')
    n_miss  = len(missing)
    n_score = len(score)

    fig, (ax_s, ax_p) = plt.subplots(
        2, 1, figsize=(15, 7), sharex=True,
        gridspec_kw=dict(height_ratios=[1, 1], hspace=0.12))
    fig.suptitle(
        f'{stem}  —  score↔performance alignment\n'
        f'{n_match}/{len(perf)} notes matched  ·  {n_corr} correct · {n_perr} pitch-error · '
        f'{n_extra} extra(red) · {n_miss}/{n_score} score notes missing(purple)',
        fontweight='bold', fontsize=11)

    # ---- top: reference score (score-time, bars sized by note duration) ----
    matched_ids = {p['score_id'] for p in perf if p['score_id'] != '*'}
    for n in score:
        on = score_sec(n['tick'])
        w  = max(score_sec(n['tick'] + n['dur']) - on, 0.05)
        colr = '#1f77b4' if n['id'] in matched_ids else C_MISSING
        ax_s.barh(n['pit'], w, left=on, height=0.6, color=colr, alpha=0.9,
                  edgecolor='black', linewidth=0.3)
        if n['lyric']:
            ax_s.text(on + w / 2, n['pit'] + 0.45, n['lyric'], fontsize=8,
                      ha='center', va='bottom', color='#222222', clip_on=True)
    ax_s.set_ylabel('score pitch (MIDI)')
    ax_s.set_title('REFERENCE score — laid out in score-time (bar width = note duration); '
                   'blue = matched, purple = missing; lyric above each note',
                   fontsize=9, loc='left')
    ax_s.grid(axis='y', alpha=0.2)

    # ---- bottom: aligned performance (performance clock) ----
    for p in perf:
        dur = max(p['offtime'] - p['ontime'], 0.05)
        colr = '#d62728' if p['score_id'] == '*' else COL.get(p['err'], '#2ca02c')
        ax_p.barh(p['pitch'], dur, left=p['ontime'], height=0.6, color=colr, alpha=0.8)
    ax_p.set_ylabel('performance pitch (MIDI)')
    ax_p.set_xlabel('time (s)  —  bottom: performance clock;  '
                    'top: score-time scaled to the audio span (∝ note duration)')
    ax_p.set_title('ALIGNED performance  (green = correct, orange = pitch error, red = extra)',
                   fontsize=9, loc='left')
    ax_p.grid(axis='y', alpha=0.2)

    # comparable pitch lanes
    allp = [p['pitch'] for p in perf] + [n['pit'] for n in score]
    if allp:
        lo, hi = min(allp) - 2, max(allp) + 2
        ax_s.set_ylim(lo, hi)
        ax_p.set_ylim(lo, hi)
    ax_p.set_xlim(t_lo - 1.0, t_hi + 1.0)

    # ---- connectors between matched pairs (score-time -> performance-time) ----
    for p in perf:
        if p['score_id'] == '*' or p['score_id'] not in id2score:
            continue
        sn = id2score[p['score_id']]
        con = ConnectionPatch(
            xyA=(score_sec(sn['tick']), sn['pit']), coordsA=ax_s.transData,
            xyB=(p['ontime'], p['pitch']),          coordsB=ax_p.transData,
            color=COL.get(p['err'], '#2ca02c'), alpha=0.35, linewidth=0.8)
        fig.add_artist(con)

    ax_s.legend(handles=[
        Patch(facecolor='#1f77b4', label='matched score note'),
        Patch(facecolor=C_MISSING, label='missing score note'),
    ], loc='upper right', fontsize=8)
    ax_p.legend(handles=[
        Patch(facecolor='#2ca02c', label='correct'),
        Patch(facecolor='#ff7f0e', label='pitch error'),
        Patch(facecolor='#d62728', label='extra note'),
    ], loc='upper right', fontsize=8)

    plt.savefig(out_path, dpi=110, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--limit', type=int, default=None)
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    matches = sorted(glob.glob(os.path.join(ALIGN_DIR, '*_match.txt')))
    if args.limit:
        matches = matches[:args.limit]

    print(f'Rendering {len(matches)} alignment figures ...')
    for mp in matches:
        stem = os.path.basename(mp)[:-len('_match.txt')]
        fx = os.path.join(ALIGN_DIR, f'{stem}_fmt3x.txt')
        if not os.path.isfile(fx):
            print(f'  SKIP {stem}: no fmt3x')
            continue
        out = os.path.join(OUT_DIR, f'{stem}.png')
        visualize(stem, mp, fx, out)
        print(f'  {stem}  ->  {os.path.basename(out)}')
    print(f'\nDone. PNGs in: {OUT_DIR}')


if __name__ == '__main__':
    main()
