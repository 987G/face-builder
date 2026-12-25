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


# ---- the head with its look (Face Builder's window) -------------------------------------------------------------------
LOOK_LIGHT = 1.2                 # the catalogue's renders were filmed in the editor's dim light: L* times this ...
LOOK_TOP = 88.0                  # ... at most
LOOK_CHROMA = 0.85               # that light is warm too
HAIR_LIGHT, HAIR_CHROMA = 1.5, 1.6   # hair comes out darker and duller still in those renders
HAIR_COVER = (0.55, 0.85, 0.95)  # how much of the skin a beard hides at Stubble / Medium / Full
WHITE_OF_EYE = (232, 228, 222)
FINE = 2                         # drawn this many times larger ...
LOOK_MARGIN = 0.12               # ... with this much room around the head, for hair that stands off,
LOOK_UP = 0.03                   # and a little more of it above
IRIS = 0.20                      # the iris's radius, in eye openings' widths


def _srgb(lab, light=LOOK_LIGHT, chroma=LOOK_CHROMA) -> np.ndarray:
    """(3,) 0..255 of a catalogue render's CIELAB, brightened to daylight."""
    L = min(float(lab[0]) * light, LOOK_TOP)
    y = (L + 16) / 116
    f = np.array([y + lab[1] * chroma / 500, y, y - lab[2] * chroma / 200])
    xyz = np.where(f ** 3 > 0.008856, f ** 3, (f - 16 / 116) / 7.787) * [0.9505, 1.0, 1.089]
    c = np.clip(xyz @ np.array([[3.2406, -0.9689, 0.0557], [-1.5372, 1.8758, -0.2040], [-0.4986, 0.0415, 1.0570]]), 0, 1)
    return 255 * np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


def look_texture(app, tables, cat) -> np.ndarray:
    """(256, 512, 3) the skin of an Appearance on the head's texture layout: skin tone, hair on the scalp, brows and
    facial hair in their colours (styles.StyleTables' masks, lookcolour.Catalogue's renders)."""
    from .styles import TEX_WH
    tex = np.empty((TEX_WH[1], TEX_WH[0], 3))
    tex[:] = _srgb(cat.lab('skin', app.skin_u, app.skin_v))

    def lay(group, index, colour, cover=1.0):
        if not 0 <= index < len(tables.masks[group]):
            return
        m = tables.masks[group][index]
        x, y = tables.origin[group]
        part = tex[y:y + m.shape[0], x:x + m.shape[1]]
        a = np.clip(m * cover, 0, 1)[..., None]
        part[:] = part * (1 - a) + colour * a
    lay('hair', app.hair_style - 1, _srgb(cat.lab('hair', app.hair_color_u, app.hair_color_v), HAIR_LIGHT, HAIR_CHROMA), 0.95)
    lay('brows', app.brow_style, _srgb(cat.lab('brow', app.brow_color_u, app.brow_color_v), HAIR_LIGHT, HAIR_CHROMA), 0.9)
    beard = _srgb(cat.lab('beard', app.facial_hair_color_u, app.facial_hair_color_v), HAIR_LIGHT, HAIR_CHROMA)
    for i, style in enumerate(app.facial_hair_style):
        lay('facial_hair', style - 1, beard, HAIR_COVER[min(app.get_fh_length(i), 2)])
    return tex


def _sample(tex, uv) -> np.ndarray:
    """Bilinear samples of a texture at (n, 2) UVs."""
    h, w = tex.shape[:2]
    x, y = np.clip(uv[:, 0] * w - 0.5, 0, w - 1.001), np.clip(uv[:, 1] * h - 0.5, 0, h - 1.001)
    i, j = x.astype(int), y.astype(int)
    fx, fy = (x - i)[:, None], (y - j)[:, None]
    return ((tex[j, i] * (1 - fx) + tex[j, i + 1] * fx) * (1 - fy)
            + (tex[j + 1, i] * (1 - fx) + tex[j + 1, i + 1] * fx) * fy)


def _paint_eye(picture, lids, iris, side):
    """An eyeball inside the lids (n, 2) drawn into a view: white, iris and pupil under the upper lid's shadow."""
    import cv2
    big = 4                                                      # drawn larger, for smooth edges
    x0, y0 = np.floor(lids.min(0)).astype(int) - 2
    x1, y1 = np.ceil(lids.max(0)).astype(int) + 3
    w, h = x1 - x0, y1 - y0
    m = np.zeros((h * big, w * big), np.uint8)
    cv2.fillPoly(m, [np.round((lids - [x0, y0]) * big).astype(np.int32)], 255)
    yy, xx = (np.mgrid[:h * big, :w * big] + 0.5) / big
    wide, tall = np.ptp(lids[:, 0]), np.ptp(lids[:, 1])
    r = IRIS * wide * (1.9 if side else 1.0)
    cx, cy = lids.mean(0) - [x0, y0]
    cx = lids[:, 0].max() - x0 - 0.30 * wide if side else cx
    squash = 0.45 if side else 1.0                               # the iris seen from the side
    d = np.hypot((xx - cx) / squash, yy - cy + 0.06 * tall)
    c = np.empty((h * big, w * big, 3))
    c[:] = WHITE_OF_EYE
    ring = d < r
    c[ring] = iris * (1.05 - 0.5 * (d[ring] / r)[:, None] ** 5)
    c[d < 0.42 * r] = 12.0
    c *= (0.62 + 0.38 * np.clip((yy - (cy - tall / 2)) / max(0.6 * tall, 1e-6), 0, 1))[..., None]
    c[np.hypot(xx - cx + 0.3 * r, yy - cy + 0.4 * r) < 0.17 * r] = 245.0
    a = m[..., None] / 255.0
    part = picture[y0:y1, x0:x1].astype(float)
    small = cv2.resize(c * a, (w, h), interpolation=cv2.INTER_AREA)
    cover = cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA)[..., None]
    picture[y0:y1, x0:x1] = np.clip(part * (1 - cover) + small, 0, 255)


def render_look(pos_ft: np.ndarray, head, app, tables, cat, corr, grown=()) -> Image.Image:
    """render_shape's picture in the look of an Appearance: skin tone, brows, facial hair, the hairline and the eyes in
    their colours (corr: correspond.load(), where the eyelids sit on the head), and the hair and long beards themselves,
    strand by strand (grown: strands.grown(); without it only the hairline). Drawn FINE times larger, then averaged."""
    from . import strands
    from .eyecolour import IRIS_EYES
    n = head.n_head01
    p = np.asarray(pos_ft, np.float64)[:n]
    nrm = _normals(p, head.tris, head.nrm[:n])
    tex, uv = look_texture(app, tables, cat), head.uv[:n]
    iris = _srgb(cat.eye_lab[min(app.eye_color, 15)])
    points = np.einsum('nk,nkd->nd', corr.bary, p[head.tris[corr.tri]])
    tones = {'hair': ('hair', app.hair_color_u, app.hair_color_v),
             'beard': ('beard', app.facial_hair_color_u, app.facial_hair_color_v)}
    locks = [(_srgb(cat.lab(*tones[group]), HAIR_LIGHT, HAIR_CHROMA), strands.lines(s, p, head),
              1 if np.median(s.length) < strands.THIN else 2) for group, s in grown]
    size = HALF * FINE
    span = max(np.ptp(p[:, 0]), np.ptp(p[:, 1]), np.ptp(p[:, 2]))
    scale = size * (1 - 2 * LOOK_MARGIN) / span
    out = []
    for side in (False, True):
        x, y, z, lit = _view(p, nrm, side)
        cx, cy = (x.min() + x.max()) / 2, (y.min() + y.max()) / 2 + LOOK_UP * span

        def project(q):
            a, d = (q[:, 2], -q[:, 0]) if side else (q[:, 0], q[:, 2])
            return (a - cx) * scale + size / 2, (cy - q[:, 1]) * scale + size / 2, d
        xy = np.stack(project(p)[:2], 1)
        tid, bary, _ = raster(xy, head.tris, size, size, z)
        m = tid >= 0
        t, b = head.tris[tid[m]], bary[m].astype(float)
        shade = AMBIENT + (1 - AMBIENT) * np.clip(np.einsum('nk,nk->n', b, lit[t]), 0, 1)
        half = np.empty((size, size, 3))
        half[:] = BACKGROUND
        half[m] = np.clip(_sample(tex, np.einsum('nk,nkd->nd', b, uv[t])) * (0.25 + 0.8 * shade[:, None]), 0, 255)
        for _, lids in (IRIS_EYES[:1] if side else IRIS_EYES):
            _paint_eye(half, np.stack(project(points[list(lids)])[:2], 1), iris, side)
        if locks:
            depth = np.full((size, size), -np.inf)
            depth[m] = np.einsum('nk,nk->n', b, z[t])
            light, view = (np.array(v, float) for v in (((-1.0, 0.8, 0.3), (-1.0, 0.0, 0.0)) if side else
                                                        ((0.25, 0.8, 1.0), (0.0, 0.0, 1.0))))
            for tone, lines, width in locks:
                near = strands.paint(half, depth, lines, project, tone, light / np.linalg.norm(light), view, width)
                depth = np.maximum(depth, near)
        out.append(half.reshape(HALF, FINE, HALF, FINE, 3).mean((1, 3)))
    return Image.fromarray(np.clip(np.hstack(out), 0, 255).astype(np.uint8), 'RGB')
