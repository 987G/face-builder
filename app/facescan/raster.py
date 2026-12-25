"""Triangle rasteriser in numpy (many triangles at a time, all pixels of their bounding boxes at once): which triangle covers each pixel
centre and with which barycentric weights, optionally keeping the nearest (largest depth) triangle per pixel.
Used for the texture layout (styles.texel_map), the camera's view of the head (what the photo can see) and the preview."""
import numpy as np

EPS = 1e-7
CHUNK = 400_000                   # pixels looked at together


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
    ts = np.flatnonzero(ok)
    if not len(ts):
        return tid, bary, zbuf
    wide = hi[ts, 0] - lo[ts, 0] + 1
    count = wide * (hi[ts, 1] - lo[ts, 1] + 1)
    group = (np.cumsum(count) - count) // CHUNK
    flat_tid, flat_bary = tid.ravel(), bary.reshape(-1, 3)
    flat_z = zbuf.ravel() if zbuf is not None else None
    for s, e in zip(np.flatnonzero(np.diff(group, prepend=-1)), np.append(np.flatnonzero(np.diff(group)) + 1, len(ts))):
        n = count[s:e]
        k = np.repeat(np.arange(s, e), n)
        at = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
        t = ts[k]
        x, y = lo[t, 0] + at % wide[k], lo[t, 1] + at // wide[k]
        X, Y = x + 0.5, y + 0.5
        ax, ay, bx, by, cx, cy = tri[t].reshape(-1, 6).T
        l1 = ((X - ax) * (cy - ay) - (Y - ay) * (cx - ax)) / det[t]
        l2 = ((bx - ax) * (Y - ay) - (by - ay) * (X - ax)) / det[t]
        l0 = 1.0 - l1 - l2
        m = np.flatnonzero((l0 >= -EPS) & (l1 >= -EPS) & (l2 >= -EPS))
        t, l0, l1, l2, pix = t[m], l0[m], l1[m], l2[m], y[m] * w + x[m]
        if zbuf is not None:
            za, zb, zc = np.asarray(depth)[tris[t]].T
            z = l0 * za + l1 * zb + l2 * zc
            m = np.flatnonzero(z > flat_z[pix])[::-1]
            m = m[np.argsort(z[m], kind='stable')]            # the nearest last, the first triangle last among equals
            t, l0, l1, l2, pix = t[m], l0[m], l1[m], l2[m], pix[m]
            flat_z[pix] = z[m]
        flat_tid[pix] = t                                     # the last one written stays
        flat_bary[pix] = np.stack([l0, l1, l2], 1)
    return tid, bary, zbuf
