"""segmentation._label as it was before row runs: a flood fill from each pixel.

The oracle test_seg_masks.py checks the row-run version against. Slow (0.16 s
on a 480 px mask), and simple enough to be plainly right.
"""

from collections import deque

import numpy as np


def flood_fill_label(mask, connectivity=8):
    """Label connected components (iterative BFS). Returns (labels, count)."""
    H, W = mask.shape
    lab = np.zeros((H, W), np.int32)
    if connectivity == 8:
        nbr = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
    else:
        nbr = ((-1, 0), (1, 0), (0, -1), (0, 1))
    cur = 0
    ys, xs = np.nonzero(mask)
    for sy, sx in zip(ys.tolist(), xs.tolist(), strict=True):
        if lab[sy, sx]:
            continue
        cur += 1
        dq = deque(((sy, sx),))
        lab[sy, sx] = cur
        while dq:
            y, x = dq.popleft()
            for dy, dx in nbr:
                ny, nx = y + dy, x + dx
                if 0 <= ny < H and 0 <= nx < W and mask[ny, nx] and not lab[ny, nx]:
                    lab[ny, nx] = cur
                    dq.append((ny, nx))
    return lab, cur
