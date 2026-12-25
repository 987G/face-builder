"""Preview picture: a head shape (e.g. editormodel.head_for) in plain grey, front and side, 1024 x 512 (render_shape).

Left half: from the front (the subject's right on the picture's left, as when facing someone). Right half: from the
subject's right, face toward the picture's right. Orthographic, the same scale in both, lit from the viewer's side and
a little above. Only head01 is drawn (no eyes, teeth or hair), so the eye openings show the background.
(v1's render of the bent head with its painted texture was retired with paint.py in Task T4.)"""
import numpy as np
from PIL import Image

from .raster import raster

HALF = 512
MARGIN = 0.06
BACKGROUND = (38, 42, 50)
AMBIENT = 0.4
GREY = 200


def _view(p, nrm, side):
    """Picture-plane x (right), y (up), depth (larger = nearer) and light-facing of the normals for one view."""
    if side:
        x, y, z = p[:, 2], p[:, 1], -p[:, 0]
        light = np.array([-1.0, 0.35, 0.25])
    else:
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        light = np.array([0.2, 0.35, 1.0])
    light /= np.linalg.norm(light)
    return x, y, z, nrm @ light


def _draw(p, nrm, tris, colour):
    """Front and side views of the triangles; colour(tri ids, barycentrics, shade) -> (n, 3) colours of the hits."""
    out = np.empty((HALF, 2 * HALF, 3), np.uint8)
    out[:] = BACKGROUND
    span = max(np.ptp(p[:, 0]), np.ptp(p[:, 1]), np.ptp(p[:, 2]))
    scale = HALF * (1 - 2 * MARGIN) / span
    for k, side in enumerate((False, True)):
        x, y, z, lit = _view(p, nrm, side)
        cx, cy = (x.min() + x.max()) / 2, (y.min() + y.max()) / 2
        xy = np.stack([(x - cx) * scale + HALF / 2, (cy - y) * scale + HALF / 2], 1)
        tid, bary, _ = raster(xy, tris, HALF, HALF, z)
        m = tid >= 0
        t = tris[tid[m]]
        b = bary[m].astype(float)
        shade = AMBIENT + (1 - AMBIENT) * np.clip(np.einsum('nk,nk->n', b, lit[t]), 0, 1)
        half = out[:, k * HALF:(k + 1) * HALF]
        half[m] = np.clip(colour(t, b, shade), 0, 255).astype(np.uint8)
    return Image.fromarray(out, 'RGB')


def _normals(p, tris, like):
    """Unit vertex normals of the mesh, turned to agree with the template's normals `like`."""
    f = np.cross(p[tris[:, 1]] - p[tris[:, 0]], p[tris[:, 2]] - p[tris[:, 0]])
    nrm = np.zeros_like(p)
    for c in range(3):
        np.add.at(nrm, tris[:, c], f)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    return -nrm if np.einsum('nd,nd->', nrm, like) < 0 else nrm


def render_shape(pos_ft: np.ndarray, head) -> Image.Image:
    """Grey picture of a head shape (e.g. editormodel.head_for), front and side, 1024 x 512, head01 only."""
    n = head.n_head01
    p = np.asarray(pos_ft, np.float64)[:n]
    nrm = _normals(p, head.tris, head.nrm[:n])
    return _draw(p, nrm, head.tris, lambda t, b, shade: np.repeat(GREY * shade[:, None], 3, 1))
