"""Simple diagram of the basic-pitch torch port (6 convs) and which layers each Exp 3 config trains.
Output: runs/261211_exp/model_architecture.png"""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import lib as L

plt = L.plt_setup()
fig, ax = plt.subplots(figsize=(15, 7.2))
ax.set_xlim(0, 15); ax.set_ylim(-0.5, 7.2); ax.axis('off')

C_IN, C_CON, C_NOTE, C_ON, C_OUT = '#e0e0e0', '#c6dbef', '#c7e9c0', '#fdd0a2', '#ffffff'


def box(x, y, w, h, title, sub, fc, lw=1.5, ec='k'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.04,rounding_size=0.12', fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h * (0.64 if sub else 0.5), title, ha='center', va='center', fontsize=12, fontweight='bold')
    ax.text(x + w / 2, y + h * 0.28, sub, ha='center', va='center', fontsize=9)
    return (x, y, w, h)


def arrow(a, b, side_a='r', side_b='l', label=None, rad=0.0):
    def pt(bx, s):
        x, y, w, h = bx
        return {'r': (x + w, y + h / 2), 'l': (x, y + h / 2), 't': (x + w / 2, y + h), 'b': (x + w / 2, y)}[s]
    p, q = pt(a, side_a), pt(b, side_b)
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=16, lw=1.4, color='k',
                                 connectionstyle=f'arc3,rad={rad}'))
    if label:
        ax.text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + 0.15, label, ha='center', fontsize=8.5, color='#444')


W, H = 1.9, 0.95
hc = box(0.2, 3.1, 1.7, 1.1, 'HCQT', '8 harm × T × 264\n(frozen, cached)', C_IN)
# contour branch (top)
c1 = box(2.6, 5.4, W, H, 'contour1', 'conv 3×39, 8→8\nReLU · 7,496 p', C_CON)
c2 = box(5.0, 5.4, W, H, 'contour2', 'conv 5×5, 8→1\nsigmoid · 201 p', C_CON)
yp = box(7.4, 5.55, 1.3, 0.65, 'Yp', '', C_OUT, ec='#1f77b4', lw=2)
# note branch (middle)
n1 = box(7.4, 3.1, W, H, 'note1', 'conv 7×7, 1→32, stride 3\n264→88 · ReLU · 1,600 p', C_NOTE)
n2 = box(9.8, 3.1, W, H, 'note2', 'conv 7×3, 32→1\nsigmoid · 673 p', C_NOTE)
yn = box(12.3, 3.25, 1.3, 0.65, 'Yn', '', C_OUT, ec='#2ca02c', lw=2)
# onset branch (bottom)
o1 = box(2.6, 0.9, W, H, 'onset1', 'conv 5×5, 8→32, stride 3\nReLU · 6,432 p', C_ON)
cc = box(9.8, 0.9, W, H, 'concat', '[Yn, onset1]\n33 ch', '#f7f7f7')
o2 = box(12.3, 0.9, W, H, 'onset2', 'conv 3×3, 33→1\nsigmoid · 298 p', C_ON)
yo = box(12.6, -0.35, 1.3, 0.6, 'Yo', '', C_OUT, ec='#ff7f0e', lw=2)

arrow(hc, c1, 't', 'l', rad=-0.3); arrow(c1, c2); arrow(c2, yp)
arrow(yp, n1, 'b', 't', label='')
ax.text(8.25, 4.7, 'Yp is the input\nof the note branch', fontsize=8.5, color='#1f77b4', va='center')
arrow(n1, n2); arrow(n2, yn)
arrow(hc, o1, 'b', 'l', rad=0.3); arrow(o1, cc, label='32 ch')
arrow(n2, cc, 'b', 't')
ax.text(10.85, 2.5, 'Yn also feeds\nthe onset head', fontsize=8.5, color='#2ca02c', va='center')
arrow(cc, o2); arrow(o2, yo, 'b', 't')

ax.text(2.6, 6.6, 'contour branch → Yp (pitch posteriorgram, 264 bins = 3 per semitone)', fontsize=10, color='#1f77b4')
ax.text(2.6, 4.45, 'note branch → Yn (note posteriorgram, 88 keys)\n= what the E-step aligns', fontsize=10, color='#2ca02c')
ax.text(2.6, 0.2, 'onset branch → Yo (onset posteriorgram, 88 keys)', fontsize=10, color='#d95f02')

# Exp 3 table
rows = [('config', 'trained layers', 'params'),
        ('B0 (S4)', 'note1 note2 onset1 onset2', '9,003'),
        ('S2', 'note2 onset2', '971'),
        ('S2on', 'onset1 onset2', '6,730'),
        ('S6', 'all six', '16,700')]
tx, ty = 10.3, 6.75
ax.text(tx, ty + 0.05, 'Exp 3 — what is trained', fontsize=10.5, fontweight='bold')
for i, r in enumerate(rows):
    y = ty - 0.3 * (i + 1)
    fw = 'bold' if i == 0 else 'normal'
    ax.text(tx, y, r[0], fontsize=9, fontweight=fw); ax.text(tx + 0.95, y, r[1], fontsize=9, fontweight=fw)
    ax.text(tx + 4.3, y, r[2], fontsize=9, fontweight=fw, ha='right')

fig.suptitle('basic-pitch (torch port): 6 trainable convs, ~16.7k parameters', fontsize=14, y=0.98)
out = os.path.join(L.EXP, 'model_architecture.png')
plt.savefig(out, dpi=150, bbox_inches='tight'); print(out)
