"""DTW path reliability via FlexDTW agreement (Pratapneni, Yuan & Tsai, ISMIR 2026).

For overlapping chunks of the global DTW path (L audio frames, hop L/5): take the induced sub-matrix of
the cost matrix, re-align it with FlexDTW (path may start anywhere on the bottom/left edge and end anywhere
on the top/right edge, chosen by length-normalized cost, same steps/weights as the global DTW), and score
the chunk by the fraction of global-path points within eps frames of the FlexDTW path. Each path point's
reliability = median over the chunks containing it.
"""
import numpy as np
from numba import njit
from scipy.ndimage import distance_transform_edt


@njit(cache=True)
def flexdtw(C, min_frac):
    """Steps (1,0),(0,1),(1,1), weight 1 each (= librosa default used by the global DTW).
    Returns path as (K,2) int array in chunk coordinates."""
    H, W = C.shape
    D = np.full((H, W), np.inf)
    L = np.zeros((H, W))                    # Manhattan length from the path's start
    P = np.full((H, W), -1, np.int8)        # 0 start, 1 diag, 2 from (i-1,j), 3 from (i,j-1)
    SI = np.zeros((H, W), np.int64)
    SJ = np.zeros((H, W), np.int64)
    for i in range(H):
        for j in range(W):
            best = np.inf
            bd = 0.0
            bl = 0.0
            bp = -1
            bsi = 0
            bsj = 0
            if i == 0 or j == 0:            # may start here
                best = C[i, j]
                bd = C[i, j]
                bl = 0.0
                bp = 0
                bsi = i
                bsj = j
            for k in range(3):
                if k == 0:
                    pi, pj, dl = i - 1, j - 1, 2.0
                elif k == 1:
                    pi, pj, dl = i - 1, j, 1.0
                else:
                    pi, pj, dl = i, j - 1, 1.0
                if pi < 0 or pj < 0 or not np.isfinite(D[pi, pj]):
                    continue
                d = D[pi, pj] + C[i, j]
                l = L[pi, pj] + dl
                v = d / (l + 1.0)
                if v < best:
                    best = v
                    bd = d
                    bl = l
                    bp = k + 1
                    bsi = SI[pi, pj]
                    bsj = SJ[pi, pj]
            D[i, j] = bd
            L[i, j] = bl
            P[i, j] = bp
            SI[i, j] = bsi
            SJ[i, j] = bsj
    # end on top row or right column, path long enough
    need = min_frac * (H + W)
    bi, bj, bv = H - 1, W - 1, np.inf
    for i in range(H):
        for j in range(W):
            if i != H - 1 and j != W - 1:
                continue
            if L[i, j] < need:
                continue
            v = D[i, j] / (L[i, j] + 1.0)
            if v < bv:
                bv = v
                bi = i
                bj = j
    out = np.zeros((H + W, 2), np.int64)
    n = 0
    i, j = bi, bj
    while True:
        out[n, 0] = i
        out[n, 1] = j
        n += 1
        p = P[i, j]
        if p == 0 or p == -1:
            break
        if p == 1:
            i -= 1
            j -= 1
        elif p == 2:
            i -= 1
        else:
            j -= 1
    return out[:n][::-1]


def path_reliability(C, wp, L=200, hop=None, eps=9, min_frac=0.5):
    """Reliability in [0,1] for every point of the global path wp ((K,2) [audio_frame, score_frame])."""
    hop = hop or max(1, L // 5)
    T = C.shape[0]
    votes = [[] for _ in range(len(wp))]
    starts = list(range(0, max(1, T - L + 1), hop))
    if starts[-1] + L < T:
        starts.append(max(0, T - L))
    for a in starts:
        sel = np.where((wp[:, 0] >= a) & (wp[:, 0] < a + L))[0]
        if len(sel) < 4:
            continue
        j0, j1 = wp[sel, 1].min(), wp[sel, 1].max()
        sub = C[a:a + L, j0:j1 + 1]
        if sub.shape[1] < 2:
            continue
        fp = flexdtw(np.ascontiguousarray(sub, dtype=np.float64), min_frac)
        grid = np.ones(sub.shape, bool)
        grid[fp[:, 0], fp[:, 1]] = False
        dist = distance_transform_edt(grid)
        local = wp[sel] - np.array([a, j0])
        agree = float(np.mean(dist[local[:, 0], local[:, 1]] <= eps))
        for k in sel:
            votes[k].append(agree)
    return np.array([np.median(v) if v else 0.0 for v in votes])


def cost_baseline(C, wp):
    """Paper's naive baseline: -C[i,j] on the path (higher = more reliable)."""
    return -C[wp[:, 0], wp[:, 1]]


def per_note(score_frames, wp, point_scores):
    """Note reliability = median score of the path points at the note's score frame."""
    out = []
    for sf in score_frames:
        j = int(round(sf))
        m = wp[:, 1] == j
        if not m.any():
            m = np.abs(wp[:, 1] - j) == np.abs(wp[:, 1] - j).min()
        out.append(float(np.median(point_scores[m])))
    return np.array(out)
