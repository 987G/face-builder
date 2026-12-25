"""The game's hair, strand by strand, on any head (Face Builder's window; look 10).

NSW\\CREATEPLAYER\\HAIR (and FACIALHAIR) hold one IFF0 file per style, the curve sets CREATEPLAYERLAYERDEF.TXT lists:
- HAIRVOID: u32 version (2021), points, strands, 0, groups; a float at +28 (mean strand length); the flag at +32 is 1 in
  the newer files.
- HAIRNURB, 16 bytes a strand: u16 u, v (the root's place on the head's texture layout, 0..65535), half s (the size of the
  box its points are packed in), half length (feet), u32 first point, u32 0.
- HAIR_VBO, 4 bytes a point: 10 + 11 + 11 bits x, y, z, 511 / 1023 / 1023 the root; times s / 2 the offset from it in feet.
  A strand has 3 k + 1 points: k cubic Bezier pieces, end to end.
- SPHRNONE: a sphere around the hair.
Read so, every strand's length is the length the file gives (correlation 1.0000 over seven styles) and every root lies on
the scalp. The flag says what the offsets are measured in: 1 the head's own axes; 0 the scalp's frame at the root: x along
the normal, y along the texture's u direction, z along normal x u. (Neighbouring strands run most alike when read so, in
all 206 files; ten files of flag 1 whose sphere lies around the origin, women's styles and one do-rag, are turned some
other way: read() refuses them.)"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HAIR_DIR, BEARD_DIR = 'NSW/CREATEPLAYER/HAIR', 'NSW/CREATEPLAYER/FACIALHAIR'
STEPS = 6                         # straight pieces a Bezier piece is drawn with
THIN = 0.045                      # feet: strands of a style with a shorter median are drawn thinner
SPHERE_UP = 0.3                   # feet: the sphere of hair in the head's axes sits higher than this
CELLS = 192                       # the texture layout's search grid


@dataclass
class Strands:
    root: np.ndarray              # (n, 2) u, v in 0..1
    first: np.ndarray             # (n,) first point ...
    end: np.ndarray               # ... and the one after the last
    points: np.ndarray            # (m, 3) feet from the root ...
    local: bool                   # ... in the scalp's frame at the root, or (False) in the head's axes
    length: np.ndarray            # (n,) feet, as the file says


def read(path) -> Strands:
    """A curve set's strands. ValueError when the file is not one, or empty."""
    from .gamehead import chunks
    path = Path(path)
    c = chunks(path.read_bytes())
    if not {'HAIRVOID', 'HAIRNURB', 'HAIR_VBO'} <= set(c):
        raise ValueError(f'{path.name} holds no hair')
    n_points, n = (int(v) for v in np.frombuffer(c['HAIRVOID'][1], '<u4', 3)[1:])
    row, pts = c['HAIRNURB'][1], c['HAIR_VBO'][1]
    if not n or len(row) < 16 * n or len(pts) < 4 * n_points:
        raise ValueError(f'{path.name} holds no strands')
    row = np.frombuffer(row, np.uint8, 16 * n).reshape(n, 16)
    root = row[:, :4].copy().view('<u2').astype(float) / 65535
    size, length = row[:, 4:8].copy().view('<f2').astype(float).T
    first = row[:, 8:12].copy().view('<u4')[:, 0].astype(int)
    end = np.append(first[1:], n_points)
    if (end - first < 4).any() or ((end - first) % 3 != 1).any():
        raise ValueError(f'{path.name}: strands of an odd number of points')
    p = np.frombuffer(pts, '<u4', n_points).astype(np.int64)
    p = np.stack([(p & 1023) - 511, (p >> 10 & 2047) - 1023, (p >> 21) - 1023], 1) / [511.0, 1023.0, 1023.0]
    p *= np.repeat(size / 2, end - first)[:, None]
    flag = int(np.frombuffer(c['HAIRVOID'][1], '<u4', 9)[8])
    height = float(np.frombuffer(c['SPHRNONE'][1], '<f4', 2)[1]) if 'SPHRNONE' in c else 0.0
    if flag == 1 and height < SPHERE_UP:
        raise ValueError(f'{path.name}: its axes are not known')
    return Strands(root, first, end, p, flag != 1, length)


_last = [None, None]               # the head looked at last, and its _layout


def _layout(head):
    """The head's triangles by cell of the texture layout: (triangles, corners' UVs, cell starts, cell members)."""
    if _last[0] is head:
        return _last[1]
    tris = head.tris
    a, b, c = (head.uv[tris[:, k]] for k in range(3))
    lo = np.clip((np.minimum(np.minimum(a, b), c) * CELLS).astype(int), 0, CELLS - 1)
    hi = np.clip((np.maximum(np.maximum(a, b), c) * CELLS).astype(int), 0, CELLS - 1)
    flat = np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])) < 1e-12
    cells, members = [], []
    for t in np.flatnonzero(~flat):
        yy, xx = np.mgrid[lo[t, 1]:hi[t, 1] + 1, lo[t, 0]:hi[t, 0] + 1]
        cells.append((yy * CELLS + xx).ravel())
        members.append(np.full(xx.size, t))
    cells, members = np.concatenate(cells), np.concatenate(members)
    order = np.argsort(cells, kind='stable')
    _last[:] = head, (np.stack([a, b, c], 1), np.searchsorted(cells[order], np.arange(CELLS * CELLS + 1)), members[order])
    return _last[1]


def roots(head, uv) -> tuple:
    """(triangle or -1, barycentric weights) of texture places on the head."""
    corner, start, member = _layout(head)
    cell = (np.clip((uv[:, 1] * CELLS).astype(int), 0, CELLS - 1) * CELLS
            + np.clip((uv[:, 0] * CELLS).astype(int), 0, CELLS - 1))
    n = start[cell + 1] - start[cell]
    who = np.repeat(np.arange(len(uv)), n)
    at = np.repeat(start[cell], n) + np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    tri = member[at]
    a, b, c = corner[tri, 0], corner[tri, 1], corner[tri, 2]
    p = uv[who]
    den = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
    w0 = ((b[:, 1] - c[:, 1]) * (p[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (p[:, 1] - c[:, 1])) / den
    w1 = ((c[:, 1] - a[:, 1]) * (p[:, 0] - c[:, 0]) + (a[:, 0] - c[:, 0]) * (p[:, 1] - c[:, 1])) / den
    w = np.stack([w0, w1, 1 - w0 - w1], 1)
    worst = w.min(1)
    order = np.lexsort((worst, who))                     # the best triangle of each place comes last
    last = np.append(who[order][1:] != who[order][:-1], True) if len(who) else np.zeros(0, bool)
    best = order[last]
    out, bary = np.full(len(uv), -1), np.zeros((len(uv), 3))
    good = best[worst[best] > -0.02]
    out[who[good]], bary[who[good]] = tri[good], w[good]
    return out, bary


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def frames(pos, head, tri, bary) -> np.ndarray:
    """(n, 3, 3) the scalp's frame at each root, in rows: normal, the texture's u direction, normal x u. pos: the head
    shape's vertices."""
    t = head.tris
    p = np.asarray(pos, float)
    e1, e2 = p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]
    a, b = head.uv[t[:, 1]] - head.uv[t[:, 0]], head.uv[t[:, 2]] - head.uv[t[:, 0]]
    det = a[:, 0] * b[:, 1] - b[:, 0] * a[:, 1]
    face = np.cross(e1, e2)
    along = (e1 * b[:, 1:2] - e2 * a[:, 1:2]) * np.sign(det)[:, None]
    normal, u = np.zeros_like(p), np.zeros_like(p)
    for k in range(3):
        np.add.at(normal, t[:, k], face)
        np.add.at(u, t[:, k], along)
    if np.einsum('nd,nd->', normal[:len(head.nrm)], head.nrm[:len(p)]) < 0:
        normal = -normal
    at = t[tri]
    n = _unit(np.einsum('nk,nkd->nd', bary, _unit(normal)[at]))
    d = np.einsum('nk,nkd->nd', bary, _unit(u)[at])
    d = _unit(d - n * np.einsum('nd,nd->n', d, n)[:, None])
    return np.stack([n, d, np.cross(n, d)], 1)


def lines(strands: Strands, pos, head) -> list:
    """The strands grown on a head shape (pos: its vertices, feet): [(strand numbers, (k, s, 3) points along them)], a
    pair for every number of Bezier pieces."""
    tri, bary = roots(head, strands.root)
    base = np.einsum('nk,nkd->nd', bary, np.asarray(pos, float)[head.tris[tri]])
    turn = frames(pos, head, tri, bary) if strands.local else None
    pieces = (strands.end - strands.first - 1) // 3
    t = np.linspace(0, 1, STEPS + 1)
    mix = np.stack([(1 - t) ** 3, 3 * (1 - t) ** 2 * t, 3 * (1 - t) * t * t, t ** 3], 1)
    out = []
    for k in np.unique(pieces):
        who = np.flatnonzero((pieces == k) & (tri >= 0))
        if not len(who):
            continue
        q = strands.points[strands.first[who][:, None] + np.arange(3 * k + 1)]
        if turn is not None:
            q = np.einsum('npk,nkd->npd', q, turn[who])
        parts = [np.einsum('sp,npd->nsd', mix[(1 if j else 0):], q[:, 3 * j:3 * j + 4]) for j in range(k)]
        out.append((who, base[who][:, None] + np.concatenate(parts, 1)))
    return out


def files(romfs, group: str = 'hair') -> list:
    """The curve set file of every hair or facial hair style: files[style - 1], None where the game has none (short beards
    are one texture)."""
    from .stylemasks import FIRST_CURVE_BEARD, LAYER_DEF, curve_set
    text = (Path(romfs) / LAYER_DEF).read_text(encoding='ascii', errors='replace')
    if group == 'hair':
        names, folder, end = curve_set(text, 'CurveSets_Hair'), HAIR_DIR, 'H'
    else:
        names = ['NULL'] * (FIRST_CURVE_BEARD - 1) + curve_set(text, 'CurveSets_FacialHairUnique')
        folder, end = BEARD_DIR, 'FH'
    paths = [None if n == 'NULL' else Path(romfs) / folder / f'{n.upper()}_G5_{end}.MOD' for n in names]
    return [p if p is not None and p.is_file() else None for p in paths]


def grown(romfs, app) -> list:
    """[('hair' or 'beard', Strands)] of an Appearance's styles; a style without a file, or one that cannot be read, is
    left out (its texture is still drawn)."""
    out = []
    for group, styles in (('beard', dict.fromkeys(app.facial_hair_style)), ('hair', [app.hair_style])):
        try:
            paths = files(romfs, group)
        except (OSError, ValueError, KeyError):
            continue
        for v in styles:
            if 0 < v <= len(paths) and paths[v - 1] is not None:
                try:
                    out.append((group, read(paths[v - 1])))
                except (OSError, ValueError):
                    pass
    return out


def paint(picture, depth, lines_, project, colour, light, view, width: int = 2, seed: int = 0):
    """Draw strands over a view of the head, in place. picture (h, w, 3) float; depth (h, w): how near the head is there
    (larger = nearer, -inf: nothing); project(points) -> x, y in pixels and depth; colour (3,) 0..255; light and view:
    unit directions. Each strand is lit along its run (Kajiya and Kay: brightest where the light meets it square), darker at
    the root, and a little lighter or darker than its neighbours. Returns how near the strands are, like depth."""
    h, w = depth.shape
    rng = np.random.default_rng(seed)
    half = light + view
    half = half / np.linalg.norm(half)
    sheen = 6.0 + 0.24 * float(np.mean(colour))          # dark hair shines less, or it would look grey
    z_at, shade_at, gloss_at = (np.full(h * w, v, np.float32) for v in (-np.inf, 0, 0))
    behind = (depth - 0.004).ravel()                     # feet; the scalp's own strands lie on it
    for who, q in lines_:
        x, y, z = project(q.reshape(-1, 3))
        x, y, z = (v.reshape(q.shape[:2]).astype(np.float32) for v in (x, y, z))
        run = np.diff(q, axis=1)
        run /= np.maximum(np.linalg.norm(run, axis=2, keepdims=True), 1e-9)
        across, shine = (np.sqrt(np.clip(1 - (run @ d) ** 2, 0, 1)) for d in (light, half))
        along = (np.arange(run.shape[1]) + 0.5) / run.shape[1]
        own = rng.uniform(0.78, 1.18, len(q))[:, None]
        shade = ((0.42 + 0.62 * across) * (0.62 + 0.42 * np.minimum(along * 2.2, 1.0)) * own).astype(np.float32).ravel()
        gloss = (sheen * shine ** 28 * own).astype(np.float32).ravel()
        x0, y0, z0 = (v[:, :-1].ravel() for v in (x, y, z))
        dx, dy, dz = (np.diff(v, axis=1).ravel() for v in (x, y, z))
        n = np.maximum(np.ceil(np.maximum(np.abs(dx), np.abs(dy))), 1).astype(np.int32)
        k = np.repeat(np.arange(len(n), dtype=np.int32), n)
        f = (np.arange(len(k), dtype=np.int32) - np.repeat(np.cumsum(n) - n, n) + np.float32(0.5)) / n[k]
        xi, yi = np.floor(x0[k] + dx[k] * f).astype(np.int32), np.floor(y0[k] + dy[k] * f).astype(np.int32)
        z = z0[k] + dz[k] * f
        m = np.flatnonzero((xi >= 0) & (yi >= 0) & (xi < w) & (yi < h))
        pix = yi[m] * w + xi[m]
        near = (z[m] > behind[pix]) & (z[m] > z_at[pix])
        m, pix = m[near], pix[near]
        order = np.argsort(z[m], kind='stable')          # the nearest written last
        m, pix = m[order], pix[order]
        z_at[pix], shade_at[pix], gloss_at[pix] = z[m], shade[k[m]], gloss[k[m]]
    z_at, shade_at, gloss_at = (v.reshape(h, w) for v in (z_at, shade_at, gloss_at))
    best, own_shade, own_gloss = z_at.copy(), shade_at.copy(), gloss_at.copy()
    behind = behind.reshape(h, w)
    for dy in range(width):                              # thicker: every strand also covers the pixels right and below
        for dx in range(width):
            if not dx and not dy:
                continue
            z = z_at[:h - dy, :w - dx]
            nearer = (z > best[dy:, dx:]) & (z > behind[dy:, dx:])
            for out, v in ((best, z_at), (own_shade, shade_at), (own_gloss, gloss_at)):
                np.copyto(out[dy:, dx:], v[:h - dy, :w - dx], where=nearer)
    on = np.isfinite(best)
    picture[on] = np.clip(np.asarray(colour) * own_shade[on][:, None] + own_gloss[on][:, None], 0, 255)
    return best
