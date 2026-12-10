// Meeting deck from runs/261208_estep_v2 -> runs/261208_estep_v2/meeting_261209.pptx
const pptxgen = require('pptxgenjs');
const path = require('path');
const { applyTheme } = require('/root/.claude/skills/synced/d86c5527-240e-438e-af18-1125280da89f_e67c2fbf-c133-47b2-b5ea-ea9f8371b487/pptx/scripts/apply_theme.js');

const RUN = '/data/hakka/mynoteem_new/runs/261208_estep_v2';
const OUTF = path.join(RUN, 'meeting_261209.pptx');
const IMG = {
  estep: ['E_estep_summary.png', 3.043], al09: ['align_viz/align_v09.png', 2.162], al19: ['align_viz/align_v19.png', 2.162],
  al06: ['align_viz/align_v06.png', 2.162],
  Abars: ['stage_a/A_accuracy_bars.png', 2.391], Aver: ['stage_a/A_per_verse.png', 2.619], Bgrid: ['stage_b/B_auroc_grid.png', 2.011],
  curves: ['train_compare/T_curves.png', 1.529], bars: ['train_compare/T_readout_bars.png', 3.261],
  subsets: ['train_compare/T_curves_subsets.png', 3.478], perverse: ['train_compare/T_per_verse.png', 2.955],
  roll: ['train_compare/T_pianoroll_v09.png', 1.765], offset: ['diag/GT_offset_fix.png', 1.667],
};

const THEME = {
  name: 'Hakka E-step', headFontFace: 'Cambria', bodyFontFace: 'Calibri',
  colors: { dk1: '1E2A32', lt1: 'FFFFFF', dk2: '17323F', lt2: 'EEF3F4', accent1: '0F7C80', accent2: 'E0A526',
            accent3: 'C8413B', accent4: '2E8B57', accent5: '6B7C85', accent6: '3D6E9E', hlink: '0F7C80', folHlink: '6B7C85' },
};

const pres = new pptxgen();
pres.layout = 'LAYOUT_WIDE';            // 13.333 x 7.5
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = 'E-step v2 — meeting';
const C = pres.SchemeColor;
const W = 13.333;

pres.defineSlideMaster({
  title: 'Title', background: { color: '17323F' },
  objects: [
    { placeholder: { options: { name: 'title', type: 'title', x: 0.8, y: 2.3, w: 11.7, h: 1.6, fontSize: 40, bold: true,
      color: C.background1, fontFace: THEME.headFontFace, valign: 'bottom' }, text: '' } },
    { placeholder: { options: { name: 'sub', type: 'body', x: 0.8, y: 4.1, w: 11.7, h: 1.2, fontSize: 18,
      color: C.accent2, valign: 'top' }, text: '' } },
  ],
});
pres.defineSlideMaster({
  title: 'Content', background: { color: 'FFFFFF' },
  objects: [
    { placeholder: { options: { name: 'title', type: 'title', x: 0.5, y: 0.3, w: 12.3, h: 0.8, fontSize: 30, bold: true,
      color: C.text2, fontFace: THEME.headFontFace, valign: 'middle', margin: 0 }, text: '' } },
  ],
  slideNumber: { x: 12.4, y: 7.0, w: 0.6, h: 0.3, fontSize: 10, color: '6B7C85' },
});
pres.defineSlideMaster({
  title: 'Section', background: { color: '0F7C80' },
  objects: [
    { placeholder: { options: { name: 'title', type: 'title', x: 0.8, y: 2.8, w: 11.7, h: 1.2, fontSize: 38, bold: true,
      color: C.background1, fontFace: THEME.headFontFace }, text: '' } },
    { placeholder: { options: { name: 'sub', type: 'body', x: 0.8, y: 4.0, w: 11.7, h: 0.8, fontSize: 18, color: C.background1 }, text: '' } },
  ],
  slideNumber: { x: 12.4, y: 7.0, w: 0.6, h: 0.3, fontSize: 10, color: 'FFFFFF' },
});

// ---------- helpers
function img(slide, key, x, y, maxW, maxH, name) {
  const [f, r] = IMG[key];
  let w = maxW, h = maxW / r;
  if (h > maxH) { h = maxH; w = maxH * r; }
  const xo = x + (maxW - w) / 2;
  slide.addImage({ path: path.join(RUN, f), x: xo, y, w, h, altText: name || f, objectName: name || key });
  return { x: xo, y, w, h };
}
function caption(slide, text, x, y, w, h) {
  slide.addText(text, { x, y, w, h, fontSize: 12, color: '6B7C85', italic: true, isTextBox: true, margin: 0, valign: 'top' });
}
function card(slide, title, items, x, y, w, h, opts = {}) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: opts.fill || 'EEF3F4' }, line: { color: opts.fill || 'EEF3F4' },
    rectRadius: 0.08, objectName: 'card ' + title });
  const runs = [{ text: title, options: { bold: true, fontSize: 15, color: opts.tc || '0F7C80', breakLine: true, paraSpaceAfter: 6 } }];
  items.forEach((t, i) => {
    const o = { bullet: { indent: 14 }, fontSize: opts.fs || 14, color: '1E2A32', paraSpaceAfter: 5 };
    if (i < items.length - 1) o.breakLine = true;
    if (Array.isArray(t)) { t.forEach((r, j) => runs.push({ text: r.text, options: { ...o, ...r.options, bullet: j === 0 ? o.bullet : false, breakLine: j === t.length - 1 ? o.breakLine : false } })); }
    else runs.push({ text: t, options: o });
  });
  slide.addText(runs, { x: x + 0.2, y: y + 0.15, w: w - 0.4, h: h - 0.3, valign: 'top', isTextBox: true, margin: 0 });
}
function stat(slide, big, label, x, y, w, color) {
  slide.addText(big, { x, y, w, h: 0.8, fontSize: 34, bold: true, color, fontFace: THEME.headFontFace, isTextBox: true, margin: 0, align: 'left' });
  slide.addText(label, { x, y: y + 0.9, w, h: 0.7, fontSize: 13, color: '1E2A32', isTextBox: true, margin: 0, valign: 'top' });
}
function table(slide, rows, x, y, w, colW, opts = {}) {
  const fs = opts.fs || 13;
  const data = rows.map((r, i) => r.map((c) => {
    const cell = typeof c === 'object' ? c : { text: String(c) };
    const base = { fontSize: fs, color: '1E2A32', valign: 'middle', margin: [3, 6, 3, 6] };
    if (i === 0) Object.assign(base, { bold: true, color: 'FFFFFF', fill: { color: '17323F' } });
    else if (opts.hl && opts.hl.includes(i)) Object.assign(base, { bold: true, fill: { color: 'D8EEEC' } });
    else Object.assign(base, { fill: { color: i % 2 ? 'FFFFFF' : 'F4F7F8' } });
    return { text: cell.text, options: { ...base, ...(cell.options || {}) } };
  }));
  slide.addTable(data, { x, y, w, colW, border: { type: 'solid', pt: 0.5, color: 'D5DDE0' }, autoPage: false });
}
const sec = (title) => pres.addSection({ title });
const content = (s, title) => { const sl = pres.addSlide({ masterName: 'Content', sectionTitle: s }); sl.addText(title, { placeholder: 'title' }); return sl; };

// ================= 1. Title
sec('Intro');
let s = pres.addSlide({ masterName: 'Title', sectionTitle: 'Intro' });
s.addText('A corrected E-step makes weak score supervision improve Hakka AMT', { placeholder: 'title' });
s.addText('E-step v2 — tested on all 20 manually annotated verses of song 1 (勸賭歌) · 2026-12-09', { placeholder: 'sub' });

// ================= 2. Takeaways
s = content('Intro', 'Takeaways');
stat(s, '0.307 → 0.368', 'Onset F1: pretrained → chosen E-step\nΔ +0.061, CI [+0.026, +0.097]', 0.5, 1.4, 4.2, '0F7C80');
stat(s, '0.194', 'Onset F1 of the original EM —\nworse than pretrained, 0 / 20 verses better', 5.0, 1.4, 3.3, 'C8413B');
stat(s, '37 % → 59 %', 'Training labels within 100 ms of manual onsets\n(old → new E-step)', 8.6, 1.4, 4.2, 'E0A526');
card(s, 'What this means', [
  'The E-step fix (timing + sung octave + f0) is what makes training useful: +0.21 onset F1 on its own',
  'The original EM pipeline was hurting the model: over-fires ~8× and in the wrong octave',
  'Reliability mask: small, not significant (+0.009). EM re-alignment: not needed',
  'Holds on held-out verses 6–20 and on the 12 verses with untouched GT',
], 0.5, 3.5, 12.3, 2.6, { fs: 16 });

// ================= 3. Setup
s = content('Intro', 'Setup');
table(s, [
  ['', ''],
  ['Test', 'Song 1, all 20 verses (never trained on) · 591 manual syllable onsets · pitch from XML (sung octave)'],
  ['Train', '118 verses, songs 2–6 and 9 (song 6 v17–24 excluded: XML ≠ audio)'],
  ['Model', 'basic-pitch (PyTorch port), only note + onset heads trained · 60 epochs · 3 seeds'],
  ['Read-out', 'Epoch 20 and 60, fixed in advance (no epoch picked on the test curve)'],
  ['Metrics', 'Onset F1 (COn, primary) · onset+pitch F1 (COnP) · ±50 ms, mir_eval'],
  ['Selection', 'E-step settings chosen on v1–5 only → v6–20 is a clean held-out check'],
].map((r, i) => i === 0 ? ['Item', 'Value'] : r), 0.5, 1.5, 12.3, [2.0, 10.3], { fs: 18 });
caption(s, '8 of the 20 manual CSVs were time-shifted; corrected from the audio alone (see "Data issues").', 0.5, 6.4, 12.3, 0.4);

// ================= 4. Chosen E-step
sec('E-step');
s = content('E-step', 'The chosen E-step');
table(s, [
  ['Step', 'Original EM', 'Chosen', 'Evidence (591 GT onsets)'],
  ['Frame → time', 'frame / 86 (drifts)', 'exact basic-pitch times', '+16 pts within 100 ms'],
  ['Label pitch', 'written octave', 'sung octave (from f0)', '107 / 146 verses sung ≠ written'],
  ['DTW cost', 'posteriorgram', '0.75 posteriorgram + 0.25 f0', '+5.6 pts, CI [+2.9, +8.5]'],
  ['Snapping', '—', 'off', '±0 at 100 ms'],
  ['Mask', 'keep all', 'drop 30 % least reliable (FlexDTW)', 'AUROC 0.61 vs 0.54 baseline'],
  ['Iterations', 're-align every 15 ep', 'none (one-shot)', 'iterating degraded labels (v1)'],
  ['pos_weight', '50', '3', 'pw 50 over-fires'],
], 0.5, 1.5, 12.3, [2.0, 2.9, 3.6, 3.8], { fs: 17 });
caption(s, 'All settings frozen from v1 (verses 1–5) before this test.', 0.5, 6.4, 12.3, 0.4);

// ================= 5. Label quality
s = content('E-step', 'Label quality: old vs new E-step');
img(s, 'estep', 0.5, 1.3, 12.3, 4.1, 'E-step label quality figure');
card(s, 'Observations', [
  'New E-step: +22 pts of labels within 100 ms; the mask adds another +8 on the notes it keeps',
  'Same gain on held-out v6–20 (36 → 56 → 63 %) — not overfit to the selection verses',
  'Reliability score works only weakly (AUROC ≈ 0.6) but beats the cost baseline everywhere',
], 0.5, 5.55, 12.3, 1.45, { fs: 14 });

// ================= 6-7. Alignment piano rolls
s = content('E-step', 'Alignment vs ground truth — typical verse (v9)');
img(s, 'al09', 0.5, 1.2, 9.2, 5.9, 'alignment piano roll verse 9');
card(s, 'How to read', [
  'Yellow = GT notes, black lines = your taps',
  'Boxes = E-step labels; ▼ green ≤ 100 ms, red > 100 ms',
  'Dashed grey = masked',
], 9.95, 1.3, 2.9, 2.6, { fs: 13 });
card(s, 'Observation', [
  'Old labels drift late as the verse goes on (frame/86)',
  'New: 30 % → 70 % within 100 ms',
], 9.95, 4.1, 2.9, 2.6, { fs: 13, tc: 'C8413B' });

s = content('E-step', 'Alignment vs ground truth — hard verse (v19)');
img(s, 'al19', 0.5, 1.2, 9.2, 5.9, 'alignment piano roll verse 19');
card(s, 'Observation', [
  'Old E-step loses track mid-verse: median error 3.6 s',
  'f0 keeps the path on track: 11 % → 39 % within 100 ms',
  'Still the hardest verse — long melismas, weak posteriorgram',
], 9.95, 1.3, 2.9, 3.6, { fs: 13, tc: 'C8413B' });

// ================= 8. Stage A
s = content('E-step', 'Alignment cost: f0 mix now helps significantly');
img(s, 'Abars', 0.5, 1.2, 7.6, 3.2, 'stage A accuracy bars');
img(s, 'Aver', 0.5, 4.45, 7.6, 2.9, 'stage A per-verse error');
card(s, 'Observations', [
  'Old timing (A0): −16 pts vs exact timing',
  'f0 mix (α = .25 – .75): +5.6 to +7.1 pts within 100 ms, CI excludes 0',
  'Partly a rescue: posteriorgram-only DTW fails on v19 / v20 (2–3.5 s error)',
  'Without v19 / v20 f0 still adds +3 pts',
  'With 5 verses (v1) this was not significant',
], 8.4, 1.3, 4.45, 4.3, { fs: 15 });

// ================= 9. Stage B
s = content('E-step', 'Reliability score (FlexDTW agreement)');
img(s, 'Bgrid', 0.5, 1.2, 7.8, 5.7, 'stage B AUROC grid');
card(s, 'Observations', [
  'AUROC 0.55–0.70 depending on chunk size — paper reports 0.97 on piano',
  'Cost baseline ≈ 0.5 (chance)',
  'Frozen choice L = 200, ε = 17 stays within the good region on 20 verses',
  'Drop 30 % → kept labels 59 → 66 % within 100 ms',
], 8.6, 1.3, 4.25, 3.9, { fs: 15 });

// ================= 10. Runs
sec('Training');
s = content('Training', 'Training comparison: 5 runs, one change at a time');
table(s, [
  ['Run', 'Labels', 'pos_weight', 'Re-align', 'Isolates'],
  ['P', '— (pretrained)', '—', '—', 'starting point'],
  [{ text: 'E0', options: { color: 'C8413B', bold: true } }, 'old framedtw labels', '50', 'every 15 ep', 'original EM'],
  ['E1', 'old labels', '3', 'no', 'training recipe'],
  ['E2', 'new E-step', '3', 'no', 'label fix'],
  [{ text: 'E3', options: { color: '2E8B57', bold: true } }, 'new E-step + mask', '3', 'no', 'mask → chosen'],
], 0.5, 1.5, 12.3, [1.1, 3.4, 2.3, 2.1, 3.4], { fs: 20, hl: [5] });
caption(s, 'Same data, model, optimizer and decoder for all runs. Evaluated on the 20 test verses after every epoch.', 0.5, 5.6, 12.3, 0.4);

// ================= 11. Curves
s = content('Training', 'Epoch by epoch on the test song');
img(s, 'curves', 0.5, 1.2, 8.4, 5.6, 'epoch curves');
card(s, 'Observations', [
  'E2 / E3 above pretrained from epoch 1, flat to epoch 60',
  'E0 peaks at epoch 2, then stays ~0.11 below pretrained; re-alignment never fixes it',
  'E0: recall 0.87, precision 0.11 → fires everywhere',
  'E1 (old labels, pw 3) under-fires → the labels are the problem, not the weight',
  'COnP of E2 / E3 slowly declines (0.29 → 0.24)',
], 9.15, 1.3, 3.7, 5.6, { fs: 13 });

// ================= 12. Read-out
s = content('Training', 'Read-out at epoch 20 / 60');
img(s, 'bars', 0.5, 1.2, 12.3, 3.3, 'read-out bars');
table(s, [
  ['Comparison', 'Δ onset F1 @20 [95 % CI]', 'Verses better', 'Δ note F1 (COnP) @20'],
  ['E3 − E0  chosen vs original EM', '+0.174 [+0.144, +0.205]', '20 / 20', '+0.210 [+0.187, +0.236]'],
  ['E3 − P   chosen vs pretrained', '+0.061 [+0.026, +0.097]', '14 / 20', '+0.028 [−0.002, +0.057]'],
  ['E2 − E1  label fix', '+0.213 [+0.174, +0.255]', '20 / 20', '+0.159 [+0.127, +0.189]'],
  ['E3 − E2  mask', '+0.009 [−0.002, +0.021]', '12 / 20', '+0.007 [−0.001, +0.016]'],
], 0.5, 4.65, 12.3, [4.0, 3.2, 1.9, 3.2], { fs: 13, hl: [1, 2] });

// ================= 13. Robustness
s = content('Training', 'Robust across test subsets');
img(s, 'subsets', 0.5, 1.2, 12.3, 3.55, 'subset curves');
table(s, [
  ['Onset F1 @ epoch 20', 'P', 'E0', 'E3', 'E3 − P [CI]'],
  ['All 20 verses', '0.307', '0.194', '0.368', '+0.061 [+0.026, +0.097]'],
  ['Held-out v6–20', '0.299', '0.192', '0.353', '+0.053 [+0.018, +0.089]'],
  ['12 clean-GT verses', '0.306', '0.203', '0.406', '+0.100 [+0.060, +0.138]'],
], 0.5, 4.95, 12.3, [3.3, 1.5, 1.5, 1.5, 4.5], { fs: 14 });

// ================= 14. Per verse
s = content('Training', 'Per verse: where the gain comes from');
img(s, 'perverse', 0.5, 1.2, 12.3, 4.2, 'per-verse F1');
card(s, 'Observations', [
  'E3 beats E0 on every verse; beats pretrained on 14 / 20',
  'Losses vs pretrained cluster on time-corrected verses (gold) and v19 — GT or alignment is hardest there',
], 0.5, 5.6, 12.3, 1.3, { fs: 14 });

// ================= 15. Transcription example
s = content('Training', 'Transcription example (held-out v9, epoch 20)');
img(s, 'roll', 0.5, 1.2, 9.6, 5.8, 'transcription piano roll');
card(s, 'Observation', [
  'Pretrained: 52 notes, F1 0.30',
  'Original EM: 429 notes, F1 0.19 — noise across the whole range',
  'Chosen: 46 notes, F1 0.42 — close to the 49 reference notes',
], 10.35, 1.3, 2.5, 3.8, { fs: 13 });

// ================= 16. Data issues
sec('Wrap-up');
s = content('Wrap-up', 'Data issues found — please check');
img(s, 'offset', 0.5, 1.2, 7.8, 5.9, 'GT offset diagnosis');
card(s, 'Manual CSVs', [
  '8 / 20 shifted vs the wav (v7, 10, 11, 12, 20: +2–2.7 s; v19: −1.3 s; v16, 18: small)',
  'Corrected by audio onset strength only (no model); reported separately',
], 8.55, 1.3, 4.3, 3.0, { fs: 13, tc: 'C8413B' });
card(s, 'Training data', [
  'Song 6 v17–24: XML ≠ audio (e.g. 5.5 s vs 46 notes) → excluded',
  'Song 9: XML name mismatch → fixed, now used',
], 8.55, 4.5, 4.3, 2.5, { fs: 13, tc: 'C8413B' });

// ================= 17. Conclusions
s = content('Wrap-up', 'Conclusions & observations');
card(s, 'Conclusions', [
  'Chosen E-step → first fine-tune that beats pretrained basic-pitch on Hakka (+0.061 onset F1)',
  'The old EM made the model worse; the fix is in the labels (timing + octave + f0)',
  'One-shot training is enough; no EM iterations needed',
], 0.5, 1.4, 6.0, 4.0, { fs: 18 });
card(s, 'Observations / caveats', [
  'Mask helps label quality but not the model (n.s.)',
  'f0 matters mostly as a safety net against DTW failures',
  'Absolute F1 still low (0.37); one test song only',
  'COnP declines with training — model may learn written, not sung, pitch',
], 6.83, 1.4, 6.0, 4.0, { fs: 18, tc: 'C8413B' });

// ================= 18. Next steps
s = content('Wrap-up', 'Next steps');
card(s, '1 · Fix the data', ['Verify the 8 shifted CSVs', 'Fix song 6 XML / audio pairing'], 0.5, 1.5, 3.9, 2.6, { fs: 17 });
card(s, '2 · More data', ['Segment audio for songs with XML (7, 10–16)', '≈ 2× training verses'], 4.72, 1.5, 3.9, 2.6, { fs: 17 });
card(s, '3 · Pitch labels', ['Take pitch from f0 inside each aligned note', 'Target the COnP decline'], 8.93, 1.5, 3.9, 2.6, { fs: 17 });
caption(s, 'Details: runs/261208_estep_v2/REPORT.md', 0.5, 4.5, 12.3, 0.4);

(async () => {
  await pres.writeFile({ fileName: OUTF });
  await applyTheme(OUTF, THEME);
  console.log('wrote', OUTF);
})();
