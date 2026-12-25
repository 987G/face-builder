"""Triangle rasteriser in numpy (one triangle at a time, its bounding box at once): which triangle covers each pixel
centre and with which barycentric weights, optionally keeping the nearest (largest depth) triangle per pixel.
Used for the texture layout (styles.texel_map), the camera's view of the head (what the photo can see) and the preview."""
import numpy as np

EPS = 1e-7


def raster(xy, tris, w, h, depth=None):
    """xy: (V, 2) positions in pixels (x right, y down; pixel (i, j) has its centre at (i + 0.5, j + 0.5)).
    tris: (T, 3) vertex indices. depth: optional (V,), larger = nearer (z-buffer keeps the largest).
    Returns tid (h, w) int32 (-1 = nothing), bary (h, w, 3) float32, z (h, w) float64 (-inf = nothing; only with
    depth, else None). Without depth a later triangle overwrites an earlier one."""
    xy = np.asarray(xy, float)
    tris = np.asarray(tris)
    tid = np.full((h, w), -1, np.int32)
    bary = np.zeros((h, w, 3), np.float32)
    zbuf = np.full((h, w), -np.inf) if depth is not None else None
    tri = xy[tris]                                            # (T, 3, 2)
    lo = np.ceil(tri.min(1) - 0.5).astype(int)
    hi = np.floor(tri.max(1) - 0.5).astype(int)
    lo = np.maximum(lo, 0)
    hi = np.minimum(hi, [w - 1, h - 1])
    ok = (lo <= hi).all(1)
    det = ((tri[:, 1, 0] - tri[:, 0, 0]) * (tri[:, 2, 1] - tri[:, 0, 1])
           - (tri[:, 1, 1] - tri[:, 0, 1]) * (tri[:, 2, 0] - tri[:, 0, 0]))
    ok &= np.abs(det) > 1e-12
    for t in np.flatnonzero(ok):
        (ax, ay), (bx, by), (cx, cy) = tri[t]
        X, Y = np.meshgrid(np.arange(lo[t, 0], hi[t, 0] + 1) + 0.5, np.arange(lo[t, 1], hi[t, 1] + 1) + 0.5)
        l1 = ((X - ax) * (cy - ay) - (Y - ay) * (cx - ax)) / det[t]
        l2 = ((bx - ax) * (Y - ay) - (by - ay) * (X - ax)) / det[t]
        l0 = 1.0 - l1 - l2
        m = (l0 >= -EPS) & (l1 >= -EPS) & (l2 >= -EPS)
        if not m.any():
            continue
        sl = (slice(lo[t, 1], hi[t, 1] + 1), slice(lo[t, 0], hi[t, 0] + 1))
        if zbuf is not None:
            za, zb, zc = depth[tris[t]]
            z = l0 * za + l1 * zb + l2 * zc
            m &= z > zbuf[sl]
            zbuf[sl][m] = z[m]
        tid[sl][m] = t
        bary[sl][m] = np.stack([l0[m], l1[m], l2[m]], 1)
    return tid, bary, zbuf
