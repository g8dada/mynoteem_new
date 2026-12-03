"""Build the weekly-meeting PDF: snapping (greedy vs bipartite) in the framedtw->NoteEM pipeline."""
import json
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
_PG=[0]

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, 'runs')
OUT = os.path.join(R, '261128_snap', 'weekly_report.pdf')
NAVY, RED, BLUE, GREY = '#1f2d4d', '#D65F5F', '#4878CF', '#555555'


def img_page(pdf, title, png, caption_lines, subtitle=None):
    fig = plt.figure(figsize=(8.5, 11)); fig.patch.set_facecolor('white')
    fig.text(0.07, 0.95, title, fontsize=17, fontweight='bold', color=NAVY)
    if subtitle:
        fig.text(0.07, 0.925, subtitle, fontsize=10.5, color=GREY, style='italic')
    if png and os.path.isfile(png):
        im = plt.imread(png); h, w = im.shape[:2]; ar = h / w
        aw = 0.86; ah = aw * ar * (8.5 / 11)
        ah = min(ah, 0.52); aw = ah / ar / (8.5 / 11)
        ax = fig.add_axes([0.5 - aw / 2, 0.40, aw, ah]); ax.imshow(im); ax.axis('off')
    y = 0.34
    for ln in caption_lines:
        bold = ln.startswith('**')
        fig.text(0.07, y, ln.replace('**', ''), fontsize=10.5 if not bold else 11.5,
                 color='#111', fontweight='bold' if bold else 'normal', wrap=True)
        y -= 0.032
    _PG[0]+=1; fig.savefig(OUT.replace('.pdf',f'_p{_PG[0]}.png'),dpi=90)
    pdf.savefig(fig); plt.close(fig)


def text_page(pdf, title, blocks):
    fig = plt.figure(figsize=(8.5, 11)); fig.patch.set_facecolor('white')
    fig.text(0.07, 0.95, title, fontsize=17, fontweight='bold', color=NAVY)
    y = 0.90
    for kind, txt in blocks:
        if kind == 'h':
            y -= 0.012
            fig.text(0.07, y, txt, fontsize=12.5, fontweight='bold', color=BLUE); y -= 0.034
        elif kind == 'b':
            fig.text(0.09, y, '•  ' + txt, fontsize=10.3, color='#111'); y -= 0.028
        else:
            fig.text(0.07, y, txt, fontsize=10.3, color='#111'); y -= 0.028
    _PG[0]+=1; fig.savefig(OUT.replace('.pdf',f'_p{_PG[0]}.png'),dpi=90)
    pdf.savefig(fig); plt.close(fig)


def main():
    snap = json.load(open(os.path.join(R, '261128_snap', 'snap_metrics.json')))
    dd = {k: json.load(open(os.path.join(R, f'261128_snap_ft_{k}', 'metrics.json')))
          for k in ['none200', 'greedy200', 'bip200']}
    pre = dd['none200']['pretrained']['f1']
    gap400 = snap['bipartite_captured'][-1] - snap['greedy_captured'][-1]

    with PdfPages(OUT) as pdf:
        # ---- Cover / TL;DR ----
        fig = plt.figure(figsize=(8.5, 11)); fig.patch.set_facecolor('white')
        fig.add_axes([0, 0.88, 1, 0.12]).axis('off')
        fig.text(0.07, 0.93, 'Snapping for Hakka AMT', fontsize=24, fontweight='bold', color=NAVY)
        fig.text(0.07, 0.90, 'basic-pitch + frame-DTW E-step  →  onset snapping  →  NoteEM fine-tune',
                 fontsize=12.5, color=BLUE)
        fig.text(0.07, 0.875, 'Weekly update · 2026-11-28', fontsize=10, color=GREY)
        blocks = [
            ('h', 'Meeting goals addressed'),
            ('b', 'basic-pitch + frame-level DTW as the E-step (coarse score->audio alignment).'),
            ('b', 'Add onset "snapping" refinement (paper arXiv:2606.11903, last author = NoteEM author).'),
            ('b', 'Wire into the NoteEM training pipeline; compare greedy vs graph-based snapping.'),
            ('h', 'Findings (stated honestly)'),
            ('b', f'MOTIVATION: the DTW E-step is only valid on genuinely-unaligned scores. On the zero-shot'),
            ('n', '     data the "labels" were already a transcription -> E-step hurt (0.61->0.44/0.25 COn F1).'),
            ('n', '     Hakka expert MusicXML is real unaligned score -> the valid setting.'),
            ('b', f'LABELS (bipartite vs greedy): essentially TIED on Hakka. Bipartite is optimal-by-design &'),
            ('n', f'     collision-free, but the objective gap is tiny (+{gap400:.3f} @400ms, ~0 @200ms) and'),
            ('n', '     greedy has 0 collisions at B>=100ms. The labels look near-identical (see panels).'),
            ('b', f'MODEL: fine-tuning OnsetsAndFrames on the aligned labels WORKS (F1 {pre:.3f}->0.22, 3x), but'),
            ('n', '     snapping variant does NOT move downstream F1 (all ~0.22). No GT -> true onset accuracy'),
            ('n', '     untestable. So "bipartite better" is NOT demonstrated on Hakka. Honest null.'),
        ]
        y = 0.82
        for kind, txt in blocks:
            if kind == 'h':
                y -= 0.015; fig.text(0.07, y, txt, fontsize=13, fontweight='bold', color=BLUE); y -= 0.038
            elif kind == 'b':
                fig.text(0.08, y, '•  ' + txt, fontsize=10.4, color='#111'); y -= 0.030
            else:
                fig.text(0.08, y, txt, fontsize=9.6, color=GREY); y -= 0.028
        _PG[0]+=1; fig.savefig(OUT.replace('.pdf',f'_p{_PG[0]}.png'),dpi=90)
        pdf.savefig(fig); plt.close(fig)

        # ---- What we ran: data / method / ML vs classical ----
        fig = plt.figure(figsize=(8.5, 11)); fig.patch.set_facecolor('white')
        fig.text(0.07, 0.95, 'What we ran — data, method, and ML vs classical', fontsize=16,
                 fontweight='bold', color=NAVY)
        fig.text(0.07, 0.925, 'Honest accounting: the novel pipeline is classical algorithms on a '
                 'pretrained net; one real ML training step (a probe).', fontsize=9.5, color=GREY, style='italic')
        rows = [
            ['Experiment', 'Data', 'Method', 'ML?'],
            ['E-step validity\n(motivation)', 'MIR-ST500 zero-shot\n82 songs, note-GT',
             'basic-pitch+OaF inference\n-> DTW -> mir_eval', 'NN inference\n+ classical DTW'],
            ['Coarse align\n(E-step)', 'Hakka 149 verses\nexpert MusicXML', 'framedtw = DTW on\nbasic-pitch chroma',
             'classical DTW\non NN features'],
            ['Snapping', 'Hakka + basic-pitch\nonset posteriorgram', 'greedy vs bipartite\nmatching (Hungarian)',
             'classical\n(no training)'],
            ['Downstream\nfine-tune (A1)', 'Hakka 149 verses\nsnapped labels', 'fine-tune OnsetsAndFrames\n(Adam, backprop)',
             'REAL ML\nTRAINING'],
        ]
        ax = fig.add_axes([0.06, 0.52, 0.88, 0.34]); ax.axis('off')
        tbl = ax.table(cellText=rows, cellLoc='left', loc='center')
        tbl.auto_set_font_size(False); tbl.set_fontsize(8.2); tbl.scale(1, 2.6)
        for (r, c), cell in tbl.get_celld().items():
            cell.set_edgecolor('#bbb')
            if r == 0:
                cell.set_facecolor(NAVY); cell.get_text().set_color('white'); cell.get_text().set_fontweight('bold')
            elif r == 4:
                cell.set_facecolor('#e8f0ff')
                if c == 3:
                    cell.get_text().set_color('#1a5e1a'); cell.get_text().set_fontweight('bold')
        notes = [
            ('h', 'Plain-language summary'),
            ('b', 'Neural nets we USED (pretrained, inference only): basic-pitch (posteriorgrams), OnsetsAndFrames.'),
            ('b', 'Neural net we actually TRAINED: OnsetsAndFrames fine-tune (gradient descent) — this IS ML, run 4x.'),
            ('b', 'Classical (NOT ML): DTW alignment, greedy/bipartite snapping — the "DTW + constraints" part.'),
            ('b', 'So the novel E-step (framedtw + snapping) = classical algorithms on a pretrained net\'s features;'),
            ('n', '     the only learning so far is the downstream fine-tune probe (a null w.r.t. snapping).'),
            ('b', 'The ML step the project aims at — training basic-pitch ITSELF (approach A) — is NOT yet done'),
            ('n', '     (blocked: needs a TensorFlow install).'),
        ]
        y = 0.44
        for kind, txt in notes:
            if kind == 'h':
                fig.text(0.07, y, txt, fontsize=12, fontweight='bold', color=BLUE); y -= 0.034
            elif kind == 'b':
                fig.text(0.08, y, '•  ' + txt, fontsize=9.8, color='#111'); y -= 0.029
            else:
                fig.text(0.08, y, txt, fontsize=9.2, color=GREY); y -= 0.027
        _PG[0]+=1; fig.savefig(OUT.replace('.pdf',f'_p{_PG[0]}.png'),dpi=90)
        pdf.savefig(fig); plt.close(fig)

        # ---- Motivation ----
        img_page(pdf, 'Why Hakka: the E-step needs a real unaligned score',
                 os.path.join(R, '261128_estep_compare', 'estep_validity_f1.png'),
                 ['**Objective check on MIR-ST500 (82 songs, note-level GT).**',
                  'The zero-shot "unaligned labels" are byte-identical to the basic-pitch transcription —',
                  'already time-aligned. So any DTW E-step (model- or basic-pitch-driven) RE-aligns already-',
                  'aligned labels and DEGRADES them below the do-nothing floor (COn F1 0.61 -> 0.44 / 0.25).',
                  '',
                  '**=> NoteEM\'s E-step is only valid when the label is a genuine score at a different tempo.**',
                  'Hakka expert MusicXML scores are exactly that -> we switch the whole study to Hakka.'],
                 subtitle='Motivation / negative control')

        # ---- Result 1: label quality ----
        img_page(pdf, 'Result 1 — Snapping label quality: bipartite > greedy',
                 os.path.join(R, '261128_snap', 'snap_mechanism.png'),
                 [f'**Objective, ground-truth-free (149 Hakka verses, {snap["n_notes"]} notes).**',
                  'LEFT: mean onset-posterior captured under the snapped labels (paper Eq.18). Bipartite >=',
                  f'greedy at every window B, and the gap WIDENS with B (+{gap400:.3f} at 400ms) — exactly',
                  'the weakly-aligned regime the paper targets.',
                  'RIGHT: greedy COLLAPSES multiple notes onto one frame at tight windows (8 @ 25ms); the',
                  'bipartite one-to-one constraint guarantees ZERO collisions at every B.'],
                 subtitle='framedtw coarse onsets snapped to basic-pitch onset posteriorgram')

        img_page(pdf, 'Result 1 (cont.) — one real example',
                 os.path.join(R, '261128_snap', 'snap_example.png'),
                 ['Green = coarse framedtw onsets (M_seq). Red X = greedy. Blue + = bipartite.',
                  'Where their windows overlap, greedy makes locally-optimal picks that conflict; bipartite',
                  'resolves them jointly, landing more onsets on true posterior peaks (here +1.36 total posterior).'],
                 subtitle='MIDI 75, B=200ms — bipartite captures more posterior than greedy')

        # ---- Result 1: framedtw-style panels (greedy ~ bipartite) ----
        img_page(pdf, 'Result 1 (cont.) — labels look near-identical',
                 os.path.join(R, '261128_snap', 'snap_panels_1_33-2HL-212B勸賭歌_verse_10.png'),
                 ['**Posteriorgram heatmap + snapped score-note boxes (framedtw top-panel format).**',
                  'Top = coarse (M_seq), middle = greedy, bottom = bipartite. Even on the most-different verse,',
                  'the greedy and bipartite boxes are visually the same — on Hakka the two methods rarely diverge.',
                  'This is the visual counterpart of the downstream null: no label difference -> no model difference.'],
                 subtitle='verse_10 (most-different) — greedy vs bipartite are nearly indistinguishable')

        # ---- Result 2: downstream ----
        img_page(pdf, 'Result 2 — Downstream fine-tune: honest null (so far)',
                 os.path.join(R, '261128_snap', 'snap_downstream.png'),
                 [f'**Fine-tune OnsetsAndFrames on each label variant; 22 held-out verses, peak-picked, fixed ref.**',
                  f'Fine-tuning WORKS: pretrained F1 {pre:.3f} -> ~0.22 (3x) — it learns to localize Hakka onsets.',
                  'But none / greedy / bipartite land within noise (0.220 / 0.225 / 0.220).',
                  '',
                  '**Why no downstream gap yet:** base model is piano-domain (weak on vocals), data is tiny',
                  '(127 train verses), and the model\'s own onset error (precision ~0.13) swamps the <=200ms',
                  'label-timing differences snapping introduces. Label gains are real but not yet M-step-visible.'],
                 subtitle='snapping improves labels; model does not yet reflect it on this small/weak-base setup')

        # ---- Conclusions ----
        text_page(pdf, 'Conclusions, where things are, next steps', [
            ('h', 'What this establishes'),
            ('b', 'The framedtw(basic-pitch frame-DTW) E-step + snapping pipeline is implemented and runs on Hakka.'),
            ('b', 'Graph-based snapping reproduces the paper on Hakka at the LABEL level (more posterior, no collisions).'),
            ('b', 'Fine-tuning on the aligned labels clearly beats the pretrained model; snapping variant not yet decisive.'),
            ('h', 'Next steps (ranked)'),
            ('b', '1. Note-level GT for a few verses (from the 1 manual-aligned song) -> measure snapping end-to-end.'),
            ('b', '2. Stronger base for the M-step: fine-tune basic-pitch itself (blocked: needs TensorFlow install).'),
            ('b', '3. More data / longer training; sweep B; then re-test the downstream gap.'),
            ('b', '4. Wire the greedy->bipartite swap into dataset.update_pts (gated) to run inside the NoteEM EM loop.'),
            ('h', 'Where the results are (all under runs/)'),
            ('n', '261128_snap/            snap_mechanism.png, snap_example.png, snap_downstream.png, *.json, THIS pdf'),
            ('n', '261128_snap_ft_{none,greedy,bip}200/   fine-tuned models + metrics.json'),
            ('n', '261128_estep_compare/   MIR-ST500 E-step validity (motivation)'),
            ('n', 'Scripts: hakka/snap.py (snapping lib+metrics), hakka/finetune_oaf.py, hakka/prepare_noteem_hakka.py'),
        ])
    print('wrote', OUT)


if __name__ == '__main__':
    main()
