"""Figures + tables for a group of training runs (train2.py) compared against B0 and P.
Usage: python report_train.py <group_name> <run> [<run> ...]      -> runs/261211_exp/<group_name>/
Writes:
  curves_heldout.png / curves_all20.png  loss (train / val / GT-onset) + COn & COnP P/R/F1 per epoch, mean ± sd over seeds
  readout_bars.png                       8 metrics at ES (headline), ep20, ep60 — held-out v6-20
  delta.png                              Δ vs B0 and vs P (COn F1, COnP F1) with 95 % CI over verses, wins/20
  per_verse.png                          per-verse COn F1 / COnP F1 at ES
  pianoroll_vNN.png                      seed-0 ES transcriptions of v6, v9, v14, v19
  summary.json, summary.md               all numbers (also tuned-threshold read-outs)
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lib as L  # noqa: E402

C = L.C
TRAIN_DIR = os.path.join(L.EXP, 'train')
READS = ('ES', 'ep20', 'ep60')
REFS = tuple(os.environ.get('REFS', 'B0,P').split(','))   # comparison references (e.g. REFS=B0,P,SOL)


def load_run(name):
    d = os.path.join(TRAIN_DIR, name)
    logs, notes = [], []
    for sd in sorted(os.listdir(d)):
        p = os.path.join(d, sd, 'log.json')
        if os.path.isfile(p):
            lg = json.load(open(p))
            if lg.get('done'):
                logs.append(lg); notes.append(json.load(open(os.path.join(d, sd, 'notes.json'))))
    return logs, notes


def counts(logs, ro, tuned=False):
    return [lg['readouts'][ro]['tuned_counts' if tuned else 'counts'] for lg in logs]


def metric_seeds(logs, ro, metric, stems, tuned=False):
    return np.array([L.pool(c, stems)[metric] for c in counts(logs, ro, tuned)])


def main(group, runs, labels=None):
    out = os.path.join(L.EXP, group)
    os.makedirs(out, exist_ok=True)
    plt = L.plt_setup()
    systems = ['P', 'B0'] + [r for r in runs if r not in ('P', 'B0')]
    data = {s: load_run(s) for s in systems}
    data = {s: v for s, v in data.items() if v[0]}
    systems = [s for s in systems if s in data]
    lab = {s: (labels or {}).get(s, s) for s in systems}
    col = L.colors_for(systems)
    summ = {'systems': {}, 'deltas': {}}
    for s in systems:
        logs = data[s][0]
        e = {}
        for ro in READS:
            e[ro] = {}
            for sub, st in L.SUBSETS.items():
                e[ro][sub] = {m: (float(metric_seeds(logs, ro, m, st).mean()), float(metric_seeds(logs, ro, m, st).std()))
                              for m in L.METRIC_KEYS + ['n_est']}
                e[ro][sub + ' (tuned thr)'] = {m: float(metric_seeds(logs, ro, m, st, True).mean()) for m in L.METRIC_KEYS}
            e[ro]['epoch'] = [lg['readouts'][ro]['epoch'] for lg in logs]
            e[ro]['tuned_thr'] = [lg['readouts'][ro]['tuned_thr'] for lg in logs]
        summ['systems'][s] = dict(n_seeds=len(logs), readouts=e, cfg=logs[0].get('cfg'), n_params=logs[0].get('n_params'))
    for s in systems:
        if s == 'P':
            continue
        for ref in REFS:
            if ref == s or ref not in data:
                continue
            for ro in READS:
                for m in ('COn_F1', 'COnP_F1'):
                    for sub in ('held-out v6-20', 'all 20 verses'):
                        summ['deltas'][f'{s} vs {ref} | {ro} | {m} | {sub}'] = L.boot_diff(
                            counts(data[s][0], ro), counts(data[ref][0], ro), L.SUBSETS[sub], m)
    L.dump(summ, os.path.join(out, 'summary.json'))
    write_md(out, group, systems, lab, summ)

    # ---------------- curves
    for sub, tag in (('held-out v6-20', 'heldout'), ('all 20 verses', 'all20')):
        st = L.SUBSETS[sub]
        fig, axs = plt.subplots(3, 3, figsize=(18, 13))
        panels = [('train_loss', 'TRAIN loss (pseudo-labels, masked)'), ('val_loss', 'VALIDATION loss (12 held-out training verses)'),
                  ('gt_onset_loss', 'GT onset loss on song 1 (diagnostic only)'),
                  ('COn_F1', f'COn F1 — {sub}'), ('COn_P', f'COn precision — {sub}'), ('COn_R', f'COn recall — {sub}'),
                  ('COnP_F1', f'COnP F1 — {sub}'), ('COnP_P', f'COnP precision — {sub}'), ('COnP_R', f'COnP recall — {sub}')]
        title_extra = {}
        for ax, (key, title) in zip(axs.ravel(), panels):
            for s in systems:
                logs = data[s][0]
                if s == 'P':
                    if key.startswith('CO'):
                        v = metric_seeds(logs, 'ES', key, st).mean()
                        ax.axhline(v, color=col[s], ls='--', lw=1.5, label=f'{lab[s]} ({v:.3f})')
                    continue
                if key.startswith('CO'):
                    Y = np.array([[L.pool(lg['epoch0']['test_counts'], st)[key]] +
                                  [L.pool(c, st)[key] for c in lg['test_counts']] for lg in logs])
                else:
                    Y = np.array([[lg['epoch0'].get(key, np.nan)] + lg[key] for lg in logs])
                x = np.arange(Y.shape[1])
                if not key.startswith('CO'):          # losses: start at epoch 1 (epoch-0 value squashes the axis)
                    e0 = np.nanmean(Y[:, 0])
                    Y = Y.copy(); Y[:, 0] = np.nan
                    if np.isfinite(e0):
                        title_extra.setdefault(key, []).append((col[s], f'{lab[s]}: {e0:.3f}'))
                mu, sd = Y.mean(0), Y.std(0)
                ax.plot(x, mu, color=col[s], lw=1.8, label=lab[s])
                ax.fill_between(x, mu - sd, mu + sd, color=col[s], alpha=.18, lw=0)
                for lg in logs:                       # ES epoch of each seed
                    ep = lg['es_epoch']
                    ax.plot(ep, mu[ep], 'v', color=col[s], ms=7, mec='k', mew=.6)
            for ep in (20, 60):
                ax.axvline(ep, color='k', ls=':', lw=.8)
            ax.set_title(title, fontsize=10); ax.set_xlabel('epoch')
            if key in title_extra:                    # epoch-0 (pretrained) loss values, one line per system
                ax.text(0.99, 0.97, 'epoch 0 (not plotted)', transform=ax.transAxes, ha='right', va='top', fontsize=7.5, color='k',
                        bbox=dict(facecolor='white', edgecolor='none', alpha=.9, pad=1), zorder=10)
                for j, (c, t) in enumerate(title_extra[key]):
                    ax.text(0.99, 0.97 - 0.055 * (j + 1), t, transform=ax.transAxes, ha='right', va='top', fontsize=7.5, color=c,
                            fontweight='bold', bbox=dict(facecolor='white', edgecolor='none', alpha=.9, pad=1), zorder=10)
        axs[1, 0].legend(fontsize=8.5)
        fig.suptitle(f'{group}: loss and test metrics per epoch (mean ± sd over seeds; ▼ = early-stopping epoch of each seed '
                     f'= min validation loss; dotted = ep20 / ep60; epoch 0 = pretrained)', fontsize=12)
        plt.tight_layout(); plt.savefig(os.path.join(out, f'curves_{tag}.png'), dpi=115); plt.close()

    # ---------------- read-out bars
    st = L.SUBSETS['held-out v6-20']
    fig, axs = plt.subplots(1, 3, figsize=(21, 5.6), sharey=True)
    keys = L.METRIC_KEYS
    for ax, ro in zip(axs, READS):
        w = .84 / len(systems)
        for k, s in enumerate(systems):
            V = np.array([[L.pool(c, st)[m] for m in keys] for c in counts(data[s][0], ro)]) * 100
            x = np.arange(len(keys)) + (k - (len(systems) - 1) / 2) * w
            ax.bar(x, V.mean(0), w, yerr=V.std(0), color=col[s], label=lab[s], capsize=2)
            for xi, v in zip(x, V.mean(0)):
                ax.text(xi, v + 1.5, f'{v:.0f}', ha='center', fontsize=6.5, rotation=90)
        ax.set_xticks(range(len(keys))); ax.set_xticklabels([L.METRIC_LABEL[k].replace(' (', '\n(') for k in keys], fontsize=8, rotation=0)
        ttl = {'ES': 'ES = early stopping on validation loss (HEADLINE)', 'ep20': 'epoch 20', 'ep60': 'epoch 60'}[ro]
        ax.set_title(ttl, fontsize=11); ax.set_ylim(0, 100)
    axs[0].set_ylabel('% (held-out v6-20, mean ± sd over seeds)'); axs[2].legend(fontsize=8.5, loc='upper right')
    fig.suptitle(f'{group}: read-outs on held-out v6-20', fontsize=12)
    plt.tight_layout(); plt.savefig(os.path.join(out, 'readout_bars.png'), dpi=125); plt.close()

    # ---------------- delta forest plot
    rows = [(s, ref) for s in systems if s != 'P' for ref in REFS if ref != s and ref in data and not (s == 'B0' and ref != 'P')]
    fig, axs = plt.subplots(1, 2, figsize=(17, 0.55 * len(rows) * 3 + 2), sharey=True)
    for ax, m in zip(axs, ('COn_F1', 'COnP_F1')):
        yl, y = [], 0
        for s, ref in rows:
            for ro in READS:
                b = summ['deltas'][f'{s} vs {ref} | {ro} | {m} | held-out v6-20']
                c = '#2ca02c' if b['lo'] > 0 else ('#d62728' if b['hi'] < 0 else '#7f7f7f')
                ax.plot([b['lo'] * 100, b['hi'] * 100], [y, y], color=c, lw=2.5 if ro == 'ES' else 1.4)
                ax.plot(b['diff'] * 100, y, 'o' if ro == 'ES' else 's', color=c, ms=8 if ro == 'ES' else 5)
                ax.text(max(b['hi'] * 100, 0) + .4, y, f"{b['diff'] * 100:+.1f}  ({b['wins']}/{b['n']} verses)", va='center', fontsize=8, color=c)
                yl.append(f'{lab[s]} − {ref}  [{ro}]'); y += 1
            y += .5; yl.append('')
        ax.axvline(0, color='k', lw=1)
        ax.set_title(f'Δ {m.replace("_", " ")} (points), 95 % CI over held-out verses', fontsize=11)
        ax.set_xlabel('percentage points')
    ticks = []
    y = 0
    for s, ref in rows:
        for ro in READS:
            ticks.append((y, f'{lab[s]} − {ref}  [{ro}]')); y += 1
        y += .5
    axs[0].set_yticks([t for t, _ in ticks]); axs[0].set_yticklabels([n for _, n in ticks], fontsize=8.5)
    axs[0].invert_yaxis()
    fig.suptitle(f'{group}: differences (green = significantly better, red = significantly worse, grey = n.s.; '
                 'circle = ES headline)', fontsize=12)
    plt.tight_layout(); plt.savefig(os.path.join(out, 'delta.png'), dpi=125); plt.close()

    # ---------------- per-verse
    fig, axs = plt.subplots(2, 1, figsize=(17, 8.5), sharex=True)
    for ax, m in zip(axs, ('COn_F1', 'COnP_F1')):
        w = .8 / len(systems)
        for k, s in enumerate(systems):
            v = [np.mean([L.pool(c, [g])[m] for c in counts(data[s][0], 'ES')]) * 100 for g in L.GT]
            ax.bar(np.arange(20) + (k - (len(systems) - 1) / 2) * w, v, w, color=col[s], label=lab[s])
        ax.axvline(4.5, color='k', lw=1.5)
        ax.set_ylabel(f'{m.replace("_", " ")} (%)'); ax.set_title(f'per-verse {m.replace("_", " ")} at ES (mean over seeds); left of the line = dev v1-5', fontsize=10.5)
    axs[1].set_xticks(range(20)); axs[1].set_xticklabels([f'v{i}' for i in range(1, 21)])
    axs[0].legend(fontsize=8.5, ncol=len(systems))
    plt.tight_layout(); plt.savefig(os.path.join(out, 'per_verse.png'), dpi=120); plt.close()

    # ---------------- piano rolls (seed 0, ES)
    for v in L.PIANO_VERSES:
        st_ = f'{C.TEST_SONG}_verse_{v:02d}'
        L.pianoroll_figure(os.path.join(out, f'pianoroll_v{v:02d}.png'), st_,
                           [(lab[s] + ('' if s == 'P' else ' (seed 0, ES)'), [tuple(n) for n in data[s][1][0]['ES'][st_]], col[s])
                            for s in systems],
                           f'{group} — song 1 verse {v} ({"dev" if v <= 5 else "held-out"})')
    print('wrote', out)


def write_md(out, group, systems, lab, summ):
    sub = 'held-out v6-20'
    lines = [f'# {group} — numbers', '', f'Subset: **{sub}** (mean ± sd over seeds; fixed thresholds onset .5 / frame .3).', '']
    for ro in READS:
        lines += [f'## Read-out {ro}' + (' (headline: early stopping on validation loss)' if ro == 'ES' else ''), '',
                  '| system | epoch(s) | COn P | COn R | **COn F1** | COnP P | COnP R | **COnP F1** | tapped COn R | tapped COnP R | #notes |',
                  '|---|---|---|---|---|---|---|---|---|---|---|']
        for s in systems:
            e = summ['systems'][s]['readouts'][ro]
            r = e[sub]
            f = lambda m: f'{r[m][0] * 100:.1f} ± {r[m][1] * 100:.1f}'  # noqa: E731
            lines.append(f"| {lab[s]} | {','.join(map(str, e['epoch']))} | {f('COn_P')} | {f('COn_R')} | **{f('COn_F1')}** | "
                         f"{f('COnP_P')} | {f('COnP_R')} | **{f('COnP_F1')}** | {f('tap_COn_R')} | {f('tap_COnP_R')} | {r['n_est'][0]:.0f} |")
        lines += ['', f'Tuned thresholds (onset, frame chosen on dev v1-5 per seed) — {sub}:', '',
                  '| system | thresholds | COn F1 | COnP F1 |', '|---|---|---|---|']
        for s in systems:
            e = summ['systems'][s]['readouts'][ro]
            lines.append(f"| {lab[s]} | {e['tuned_thr']} | {e[sub + ' (tuned thr)']['COn_F1'] * 100:.1f} | "
                         f"{e[sub + ' (tuned thr)']['COnP_F1'] * 100:.1f} |")
        lines.append('')
    lines += ['## Differences (paired bootstrap over verses; * = 95 % CI excludes 0; wins = verses improved)', '',
              '| comparison | read-out | Δ COn F1 held-out | Δ COnP F1 held-out | Δ COn F1 all 20 | Δ COnP F1 all 20 |', '|---|---|---|---|---|---|']
    for s in systems:
        for ref in REFS:
            for ro in READS:
                k = f'{s} vs {ref} | {ro} | '
                if (s == 'B0' and ref != 'P') or k + 'COn_F1 | held-out v6-20' not in summ['deltas']:
                    continue
                d = summ['deltas']
                lines.append(f"| {lab[s]} − {ref} | {ro} | {L.fmt_ci(d[k + 'COn_F1 | held-out v6-20'])} | "
                             f"{L.fmt_ci(d[k + 'COnP_F1 | held-out v6-20'])} | {L.fmt_ci(d[k + 'COn_F1 | all 20 verses'])} | "
                             f"{L.fmt_ci(d[k + 'COnP_F1 | all 20 verses'])} |")
    open(os.path.join(out, 'summary.md'), 'w').write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
