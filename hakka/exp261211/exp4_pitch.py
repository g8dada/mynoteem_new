"""Exp 4c/4d — pitch agreement between three f0 extractors (pyin, CREPE-full, PESTO) and the score.
-> runs/261211_exp/exp4_pitch/

4d (diagnostic, no training): for every GT note of song 1 (GT onset/offset, sung-octave score pitch) take the
    semitone mode of each extractor inside the note, and sort the notes into the paper's categories
    (total agreement / consistent mismatch / total disagreement / other / f0 unvoiced). Then show how P and B0
    transcribe each category (onset+pitch correct, onset only, missed).
4c  label files for training:
    N0p  = N0 + pitch_ok (>= 2 of 3 extractors agree with the label pitch) -> config PM masks the NOTE-head loss
           on the other notes (onset head still trains on them)
    N0rl = N0 with the label pitch REPLACED by the f0 consensus where all 3 extractors agree with each other
           but not with the score (config RL)
Usage: python exp4_pitch.py labels ; python exp4_pitch.py diag
"""
import json
import os
import shutil
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import estep2 as E  # noqa: E402
import labels as LB  # noqa: E402
import lib as L  # noqa: E402

C = L.C
OUT = os.path.join(L.EXP, 'exp4_pitch')
CATS = ['total agreement', 'consistent mismatch', 'total disagreement', 'other', 'f0 unvoiced']
CAT_COL = {'total agreement': '#2ca02c', 'consistent mismatch': '#d62728', 'total disagreement': '#9467bd',
           'other': '#bcbd22', 'f0 unvoiced': '#c7c7c7'}


def build_labels():
    src = os.path.join(LB.OUT, 'N0.json')
    shutil.copy(src, os.path.join(LB.OUT, 'N0p.json'))
    LB.add_pitch('N0p')
    lab = json.load(open(os.path.join(LB.OUT, 'N0p.json')))
    n_rep = n_tot = 0
    for s, v in lab.items():
        if s.startswith('_'):
            continue
        new = []
        for (on, off, p), cons in zip(v['notes'], v['f0_pitch']):
            if cons is not None and cons != p:
                new.append([on, off, float(cons)])
                n_rep += s in L.TRAIN
            else:
                new.append([on, off, p])
            n_tot += s in L.TRAIN
        v['notes'] = new
    lab['_cfg'] = dict(lab.get('_cfg', {}), note='pitch replaced by 3-extractor f0 consensus where it disagrees with the score')
    json.dump(lab, open(os.path.join(LB.OUT, 'N0rl.json'), 'w'))
    stats = {'train_pitch_ok_frac': float(np.mean([x for s in L.TRAIN for x in lab[s]['pitch_ok']])),
             'train_relabelled_frac': n_rep / n_tot}
    os.makedirs(OUT, exist_ok=True)
    json.dump(stats, open(os.path.join(OUT, 'label_stats.json'), 'w'), indent=1)
    print(stats)


def _diag_one(stem):
    g = C.load_gt(stem)
    modes = E.note_f0_modes(stem, g['ref'])
    return stem, modes


def outcome(stem, notes):
    m = L.match_verse(stem, [tuple(n) for n in notes])
    import mir_eval
    ri, rp = L._arr(C.load_gt(stem)['ref']); ei, ep = L._arr([tuple(n) for n in notes])
    onp = {r for r, _ in mir_eval.transcription.match_notes(ri, rp, ei, ep, onset_tolerance=L.TOL, offset_ratio=None)}
    on = set(m['ref_on'])
    return ['onset+pitch' if i in onp else ('onset only' if i in on else 'missed') for i in range(len(ri))]


def diag():
    os.makedirs(OUT, exist_ok=True)
    with Pool(14) as p:
        modes = dict(p.map(_diag_one, L.GT))
    cats, devs, rows = {}, [], []
    for s in L.GT:
        g = C.load_gt(s)
        cats[s] = [E.agreement_category(int(p), m) for (_, _, p), m in zip(g['ref'], modes[s])]
        for (_, _, p), m, c in zip(g['ref'], modes[s], cats[s]):
            if c == 'consistent mismatch':
                devs.append(m['pyin'] - int(p))
    systems = {}
    for name in ('P', 'B0'):
        d = os.path.join(L.EXP, 'train', name, 'seed0', 'notes.json')
        if os.path.isfile(d):
            nts = json.load(open(d))['ES']
            systems[name] = {s: outcome(s, nts[s]) for s in L.GT}
    # extractor pairwise agreement (voiced notes)
    pair = {}
    srcs = E.F0_SRCS
    for a in range(3):
        for b in range(a + 1, 3):
            x = [(m[srcs[a]], m[srcs[b]]) for s in L.GT for m in modes[s] if m[srcs[a]] is not None and m[srcs[b]] is not None]
            pair[f'{srcs[a]}-{srcs[b]}'] = float(np.mean([u == v for u, v in x]))
    score_agree = {src: float(np.mean([m[src] == int(p) for s in L.GT for (_, _, p), m in zip(C.load_gt(s)['ref'], modes[s])
                                        if m[src] is not None])) for src in srcs}
    dist = {c: float(np.mean([x == c for s in L.GT for x in cats[s]])) for c in CATS}
    tab = {}
    for name, oc in systems.items():
        tab[name] = {}
        for c in CATS:
            o = [o_ for s in L.GT for o_, c_ in zip(oc[s], cats[s]) if c_ == c]
            tab[name][c] = {k: (float(np.mean([x == k for x in o])) if o else 0.0) for k in ('onset+pitch', 'onset only', 'missed')}
            tab[name][c]['n'] = len(o)
    L.dump({'category_distribution': dist, 'n_notes': sum(len(v) for v in cats.values()), 'outcome_by_category': tab,
            'extractor_pair_agreement': pair, 'extractor_vs_score_agreement': score_agree,
            'consistent_mismatch_semitone_deviation': devs}, os.path.join(OUT, 'diag.json'))
    figure(dist, tab, devs, pair, score_agree)
    print(json.dumps(dist, indent=1)); print(json.dumps(tab, indent=1)); print(pair, score_agree)


def figure(dist, tab, devs, pair, score_agree):
    plt = L.plt_setup()
    fig, axs = plt.subplots(1, 3, figsize=(19, 5.6), gridspec_kw={'width_ratios': [1.1, 2, 1.1]})
    ax = axs[0]
    v = [dist[c] * 100 for c in CATS]
    ax.bar(range(len(CATS)), v, color=[CAT_COL[c] for c in CATS])
    for i, x in enumerate(v):
        ax.text(i, x + 1, f'{x:.1f}%', ha='center')
    ax.set_xticks(range(len(CATS))); ax.set_xticklabels([c.replace(' ', '\n') for c in CATS], fontsize=9)
    ax.set_ylabel('% of GT notes (song 1, 934)'); ax.set_title('pitch agreement of pyin / CREPE (full) / PESTO\nwith the score pitch (sung octave)', fontsize=10.5)
    ax = axs[1]
    names = list(tab)
    outs = [('onset+pitch', '#2ca02c'), ('onset only', '#ff7f0e'), ('missed', '#d62728')]
    x, ticks = 0, []
    for c in CATS[:4]:
        for name in names:
            bottom = 0
            for k, col in outs:
                h = tab[name][c][k] * 100
                ax.bar(x, h, .8, bottom=bottom, color=col, label=k if (c == CATS[0] and name == names[0]) else None)
                if h > 6:
                    ax.text(x, bottom + h / 2, f'{h:.0f}', ha='center', va='center', fontsize=8, color='w')
                bottom += h
            ticks.append((x, f"{name}\n{c.replace(' ', chr(10))}\n(n={tab[name][c]['n']})"))
            x += 1
        x += .6
    ax.set_xticks([t for t, _ in ticks]); ax.set_xticklabels([n for _, n in ticks], fontsize=7.5)
    ax.set_ylabel('% of GT notes in the category'); ax.legend(loc='upper right', fontsize=9)
    ax.set_title('how each category is transcribed (P = pretrained, B0 = current recipe; seed 0, ES)', fontsize=10.5)
    ax = axs[2]
    if devs:
        d = np.array(devs)
        bins = np.arange(-13.5, 14.5, 1)
        ax.hist(np.clip(d, -13, 13), bins=bins, color='#d62728')
        ax.set_xlabel('f0 consensus − score pitch (semitones)'); ax.set_ylabel('# notes')
    ax.set_title('consistent-mismatch notes: how far is the sung pitch from the score?\n'
                 f"extractor agreement: {', '.join(f'{k} {v * 100:.0f}%' for k, v in pair.items())}\n"
                 f"vs score: {', '.join(f'{k} {v * 100:.0f}%' for k, v in score_agree.items())}", fontsize=9)
    fig.suptitle('Exp 4d — is COnP limited by the model or by the singer departing from the score? (paper §4.1)', fontsize=12)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, 'pitch_agreement.png'), dpi=130); plt.close()


if __name__ == '__main__':
    {'labels': build_labels, 'diag': diag}[sys.argv[1]]()
