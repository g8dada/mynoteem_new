"""Overview figure: does better label quality give a better model?
x = label COn F1 of the training-label file on the test song (held-out v6-20; the labels are only scored there),
y = model COn F1 / COnP F1 at ES (mean ± sd over seeds), one point per training config.
-> runs/261211_exp/overview/label_vs_model.png  + overview.json
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lib as L  # noqa: E402
import report_train as RT  # noqa: E402
import train2 as T  # noqa: E402

OUT = os.path.join(L.EXP, 'overview')


def main(runs):
    os.makedirs(OUT, exist_ok=True)
    plt = L.plt_setup()
    st = L.SUBSETS['held-out v6-20']
    pts = {}
    lab_cache = {}
    for r in runs:
        logs, _ = RT.load_run(r)
        if not logs:
            continue
        cfg = T.cfg_of(r)
        ln = cfg['labels']
        if ln not in lab_cache:
            lab = T.load_labels(ln)
            lab_cache[ln] = L.label_metrics({s: lab[s] for s in L.GT}, st)['COn_F1']
        y = {m: RT.metric_seeds(logs, 'ES', m, st) for m in ('COn_F1', 'COnP_F1')}
        pts[r] = dict(label=ln, layers=cfg['layers'], x=lab_cache[ln], **{m: (float(v.mean()), float(v.std())) for m, v in y.items()})
    P = RT.load_run('P')[0]
    pP = {m: float(RT.metric_seeds(P, 'ES', m, st).mean()) for m in ('COn_F1', 'COnP_F1')}
    json.dump({'points': pts, 'P': pP}, open(os.path.join(OUT, 'overview.json'), 'w'), indent=1)
    fig, axs = plt.subplots(1, 2, figsize=(17, 7))
    for ax, m in zip(axs, ('COn_F1', 'COnP_F1')):
        same = {}
        for r, p in pts.items():
            k = round(p['x'], 4); same[k] = same.get(k, []) + [r]
        for r, p in pts.items():
            grp = same[round(p['x'], 4)]
            jit = (grp.index(r) - (len(grp) - 1) / 2) * 0.12          # spread configs that share labels
            c = '#1f77b4' if r == 'B0' else ('#ff7f0e' if p['layers'] != 'S4' else '#2ca02c')
            ax.errorbar(p['x'] * 100 + jit, p[m][0] * 100, yerr=p[m][1] * 100, fmt='o', color=c, ms=7, capsize=3)
            ax.annotate(r, (p['x'] * 100 + jit, p[m][0] * 100), textcoords='offset points', xytext=(5, 3), fontsize=8, rotation=25)
        ax.axhline(pP[m] * 100, color='#7f7f7f', ls='--', label=f'P pretrained ({pP[m] * 100:.1f})')
        ax.set_xlabel('training-label quality: label COn F1 on the test song, held-out v6-20 (%)')
        ax.set_ylabel(f'model {m.replace("_", " ")} at ES, held-out v6-20 (%)')
        ax.set_title(f'model {m.replace("_", " ")} vs label quality', fontsize=11)
        ax.legend(loc='lower right')
    fig.suptitle('Overview — every training config (mean ± sd over 3 seeds). blue = B0 (current recipe), green = 4 trained layers, '
                 'orange = other layer choices.\nPoints at the same x share the same labels and differ only in mask / layers / pitch handling.',
                 fontsize=11.5)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, 'label_vs_model.png'), dpi=130); plt.close()
    forest(runs, pts, pP)
    print(json.dumps(pts, indent=1))


GROUPS = [('Exp 0', ['B0']), ('Exp 1 (Yn)', ['N3']), ('Exp 2 (α)', ['AT', 'AV']),
          ('Exp 3 (layers)', ['S2', 'S2_lr3e-3', 'S2on', 'S6']),
          ('Exp 4a/b (SOLEA labels × mask)', ['SOL', 'SOL_match', 'SOL_chunk', 'SOL_none']),
          ('Exp 4c (pitch)', ['PM', 'RL']), ('Exp 5 (combos)', ['N3SOL', 'N3SOL_match', 'F_match_PM', 'F_chunk_PM'])]


def forest(runs, pts, pP):
    plt = L.plt_setup()
    st = L.SUBSETS['held-out v6-20']
    b0 = RT.load_run('B0')[0]
    rows = []
    for g, rs in GROUPS:
        rows.append(('__' + g, None))
        rows += [(r, RT.load_run(r)[0]) for r in rs if r in pts]
    fig, axs = plt.subplots(1, 2, figsize=(18, 0.36 * len(rows) + 2.2), sharey=True)
    for ax, m in zip(axs, ('COn_F1', 'COnP_F1')):
        yt, yl = [], []
        for i, (r, logs) in enumerate(rows):
            if r.startswith('__'):
                ax.axhline(i, color='k', lw=.6, alpha=.3)
                yt.append(i); yl.append(r[2:]); continue
            v = RT.metric_seeds(logs, 'ES', m, st) * 100
            if r == 'B0':
                c = '#1f77b4'; txt = ''
            else:
                b = L.boot_diff(RT.counts(logs, 'ES'), RT.counts(b0, 'ES'), L.HELD, m)
                c = '#2ca02c' if b['lo'] > 0 else ('#d62728' if b['hi'] < 0 else '#7f7f7f')
                txt = f"Δ {b['diff'] * 100:+.1f} [{b['lo'] * 100:+.1f}, {b['hi'] * 100:+.1f}]"
            ax.errorbar(v.mean(), i, xerr=v.std(), fmt='o', color=c, ms=7, capsize=3)
            ax.text(v.mean() + 1.0, i, f'{v.mean():.1f}  {txt}', va='center', fontsize=8.5, color=c)
            yt.append(i); yl.append(f"{r}   (labels {pts[r]['label']}, label F1 {pts[r]['x'] * 100:.1f})")
        ax.axvline(RT.metric_seeds(b0, 'ES', m, st).mean() * 100, color='#1f77b4', ls='--', lw=1)
        ax.axvline(pP[m] * 100, color='#7f7f7f', ls=':', lw=1.2, label=f'P pretrained {pP[m] * 100:.1f}')
        ax.set_title(f'model {m.replace("_", " ")} at ES, held-out v6-20 (mean ± sd over 3 seeds)', fontsize=11)
        ax.set_xlabel('%'); ax.legend(loc='lower left', fontsize=9)
        lo = min(pP[m] * 100, min(RT.metric_seeds(lg, 'ES', m, st).mean() * 100 for r, lg in rows if lg)) - 2
        ax.set_xlim(lo, lo + 22)
    axs[0].set_yticks(yt); axs[0].set_yticklabels(yl, fontsize=8.5); axs[0].invert_yaxis()
    for t in axs[0].get_yticklabels():
        if not t.get_text().startswith(tuple(pts)):
            t.set_fontweight('bold')
    fig.suptitle('Overview — all training configs vs B0 (dashed). Text = Δ vs B0 with 95 % CI over held-out verses; '
                 'green = significantly better, red = significantly worse, grey = n.s.', fontsize=11.5)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, 'all_configs.png'), dpi=125); plt.close()


if __name__ == '__main__':
    main(sys.argv[1:])
