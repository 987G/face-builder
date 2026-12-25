"""Facial hair, eyebrows and hair style chosen against the in-game catalogue (Task M2; styles.match_looks uses it).

The catalogue (tools\\make_catalogue_styles.py -> data\\catalogue_styles.npz) is how the game itself draws every
option on one bald, clean-shaven head with a fixed camera. A photo is laid into the same face frame (to_frame) and its
darkness against its own cheek skin compared with every option's (choose_facial_hair, choose_brow). For hair the
catalogue gives each style's side silhouette (hair_class); the photo's hair is read by hairdetect (Task T3).
"""
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import skin
from .styles import DATA, EYE_OUTER, EYES


# ---- the catalogue's face frame ---------------------------------------------------------------------------------------
# Every front shot of the in-game catalogue (evidence\catalogue: facial hair and eyebrow passes, one fixed camera) and
# every photo are laid into one face frame: FRAME x FRAME pixels, the eyes' outer corners FRAME_D apart around
# FRAME_EYES. A photo goes in by a piecewise-affine warp of its MediaPipe points (+ two rings round the face outline,
# for what grows past the jaw) onto the catalogue head's points (found by the same tracker on the render); the
# catalogue shots go in through the same warp with their own points.

FRAME = 288
FRAME_D = 96.0
FRAME_EYES = (144.0, 96.0)
FACE_OVAL = (10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176,
             149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109)
FRAME_GRID = 13                   # anchor grid over the frame (13 x 13), see anchor_pairs
STABLE_DRIFT = 2.5                # a face point is left out of the brow warp when a catalogue brow moves the tracked
                                  # point more than this (frame px): the tracker follows the drawn brow, and a warp on
                                  # those points would draw every brow alike
PAST_JAW_SCALE = 1.3              # past the jaw: inside the face outline scaled by this about its centre
LIPS_INNER = (78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191)
FOLD_RATIO = 0.3                  # a triangle shrunk below this share of the median scale in the photo is unseen
CATALOGUE = DATA / 'catalogue_styles.npz'
FH_RAMP = (0.15, 0.5)             # darkness -> hair (0 at the first, 1 at the second), facial hair pass (tuning)
BROW_RAMP = (0.2, 0.6)            # the same, eyebrows (tuning players)
SMILE_DISCOUNT = 1.0              # a full smile takes this share of the weight off the folds from nose to mouth
BEARD_GAIN = 0.01                 # the best facial hair must lower the error against the clean head by this share
                                  # (1.25 x the most any clean-shaven tuning player reached, 0.0078: catalogue_match)
FH_LAYERS = 3                     # the editor stacks up to three facial hair layers (the record's fourth stays none)
BEARD_SHOWN = 0.05                # ... and the photo must be this much darker than the clean head (hair map) where
                                  # that style draws hair (a near-clean style must not win on noise)
LAYER_GAIN = 0.005                # a further layer must lower the error by this share of the clean head's error
STUBBLE_STYLE = 73                # "Stubble": a style with no length that draws no strands
PAST_DRAWN = 0.15                 # an option grows past the jaw when it adds this much hair there (mean, hair map)
PAST_SEEN = 0.1                   # ... and is chosen only when the photo is this much darker than the clean head there
LENGTH_NAMES = ('Stubble', 'Medium', 'Full')
BROW_STRENGTH = (0.3, 2.0)        # a brow's drawn darkness may be fitted at this range of strengths
# Thin brows (Task T1, conservative): thickness = the share of the brow zone where a brow adds hair over the browless
# head (hair map over BROW_THICK_HAIR), weighted by the photo's own brow weights on both sides (photo and every
# catalogue render). When the photo's is under BROW_THIN_RATIO of the chosen style's, the thinnest-rendering style
# among the best BROW_THIN_PICK that is thinner than the chosen one and scores within BROW_THIN_MARGIN of it is taken.
# Chosen on Task M2's tuning players (best tuning exact, fewest changes): tuning exact 0.143 -> 0.161 (1 of 56
# changed), held-out 0.308 -> 0.308 (none of 39 changed) (evidence\v2-tune1\brow_rule2.py).
BROW_THICK_HAIR = 0.3
BROW_THIN_RATIO = 0.6
BROW_THIN_MARGIN = 0.2
BROW_THIN_PICK = 3
# male brows 0..16 among the 2,061 styled players of the shipped roster save (Task L's roster count)
BROW_ROSTER = (89, 403, 260, 142, 51, 103, 47, 95, 287, 83, 51, 106, 130, 91, 69, 51, 3)
# facial hair styles 0..109 worn as the MAIN layer (layer 1, the one style match writes) by the roster's styled players
# (555 of 2,016 have a layer-1 style; evidence\v2-lookdetect\roster_fh.py on the career save copy evidence\v2-labels\save)
FH_ROSTER = (0, 37, 1, 13, 37, 4, 0, 1, 3, 5, 21, 8, 7, 34, 17, 35, 5, 4, 7, 3, 4, 8, 1, 1, 16, 6, 16, 11, 13, 30, 3,
             24, 5, 1, 5, 3, 18, 28, 3, 2, 4, 3, 7, 1, 1, 0, 4, 2, 1, 2, 0, 0, 4, 0, 2, 1, 1, 2, 0, 0, 2, 0, 0, 0, 0,
             0, 0, 0, 0, 0, 0, 0, 0, 23, 0, 1, 0, 1, 15, 4, 1, 0, 0, 1, 1, 4, 1, 0, 0, 0, 0, 0, 0, 0, 2, 1, 0, 0, 10,
             5, 0, 0, 1, 2, 4, 0, 0, 1, 0, 0)
BROW_PRIOR_WEIGHT = 0.2           # how much commonness counts against the error (tuning players)
# the hair pass's side view (1280 x 720 shots, fixed camera, read off the bald shot hair_000_side.png)
SIDE_BOX = (560, 60, 1200, 715)   # x0, y0, x1, y1 of the part of the shot that holds the head
SIDE_EYE_Y, SIDE_CHIN_Y = 355, 548
SIDE_EAR_X, SIDE_EAR_TOP_Y, SIDE_EAR_BOTTOM_Y = 815, 335, 430   # the ear's back edge, top and bottom
SIDE_HAIRLINE_X = 990             # the bald scalp counted for cover: behind this x (the brow ridge) ...
SIDE_COLLAR_Y = 560               # ... and the head above the collar
SIDE_DE = 6.0                     # CIELAB change from the bald shot that counts as hair (the scene is static)


def anchor_pairs(points, frame_points, stable) -> tuple:
    """(picture pixels (K, 2), frame pixels (K, 2)): the anchors of the warp. The face points `stable` (a pass's
    anchor_idx, make_catalogue_styles.py) go to the catalogue head's `frame_points`; a grid of frame points
    (FRAME_GRID, away from them) goes back to the picture by the affine map that best takes those picture points to
    the frame, so the frame's edges and what grows past the face follow the face as a whole."""
    p = np.asarray(points, float)[list(stable), :2]
    q = np.asarray(frame_points, float)[list(stable)]
    g = np.linspace(0.0, FRAME, FRAME_GRID)
    grid = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
    grid = grid[np.min(np.linalg.norm(grid[:, None] - q[None], axis=-1), 1) > FRAME / (FRAME_GRID - 1) / 2]
    X = np.hstack([q, np.ones((len(q), 1))])
    m, *_ = np.linalg.lstsq(X, p, rcond=None)                       # frame -> picture, (3, 2)
    back = np.hstack([grid, np.ones((len(grid), 1))]) @ m
    return np.vstack([p, back]), np.vstack([q, grid])


def frame_similarity(points) -> np.ndarray:
    """(2, 3) matrix taking picture pixels to the frame by the eyes' outer corners alone."""
    p = np.asarray(points, float)
    a, b = p[EYE_OUTER[0], :2], p[EYE_OUTER[1], :2]
    v = b - a
    s = FRAME_D / max(float(np.hypot(*v)), 1e-6)
    ang = -np.arctan2(v[1], v[0])
    r = s * np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    return np.hstack([r, (np.array(FRAME_EYES) - r @ ((a + b) / 2))[:, None]])


@dataclass
class FrameWarp:
    simplex: np.ndarray           # (FRAME, FRAME) triangle of each frame pixel, -1 outside
    bary: np.ndarray              # (FRAME, FRAME, 3)
    tris: np.ndarray              # (T, 3) anchor indices
    frame_area: np.ndarray        # (T,) signed area in the frame


@lru_cache(maxsize=4)
def _warp_for(anchors_key: bytes) -> FrameWarp:
    from scipy.spatial import Delaunay
    q = np.frombuffer(anchors_key, np.float64).reshape(-1, 2)
    tri = Delaunay(q)
    yy, xx = np.mgrid[0:FRAME, 0:FRAME] + 0.5
    xy = np.stack([xx.ravel(), yy.ravel()], 1)
    s = tri.find_simplex(xy)
    t = tri.transform[np.maximum(s, 0)]
    b2 = np.einsum('nij,nj->ni', t[:, :2], xy - t[:, 2])
    bary = np.hstack([b2, 1 - b2.sum(1, keepdims=True)])
    tris = tri.simplices
    return FrameWarp(s.reshape(FRAME, FRAME), bary.reshape(FRAME, FRAME, 3), tris, _signed_area(q, tris))


def _signed_area(q, tris):
    a, b, c = q[tris[:, 0]], q[tris[:, 1]], q[tris[:, 2]]
    return 0.5 * ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))


def to_frame(rgb, points, frame_points, stable) -> tuple:
    """(rgb float 0..1 (FRAME, FRAME, 3), seen (FRAME, FRAME) bool): the picture warped into the face frame by its
    points (anchor_pairs onto the catalogue head's `frame_points`). Unseen: outside the picture, or on a triangle the
    picture shows folded or squashed (a turned face)."""
    import cv2
    rgb = np.asarray(rgb)
    src, dst = anchor_pairs(points, frame_points, stable)
    dst = np.ascontiguousarray(dst, np.float64)
    w = _warp_for(dst.tobytes())
    inside = w.simplex >= 0
    tri = w.tris[np.maximum(w.simplex, 0)]                            # (F, F, 3)
    xy = np.einsum('ijk,ijkd->ijd', w.bary, src[tri])
    h, wd = rgb.shape[:2]
    img = cv2.remap(np.ascontiguousarray(rgb, np.float32) / (255.0 if rgb.dtype == np.uint8 else 1.0),
                    xy[..., 0].astype(np.float32) - 0.5, xy[..., 1].astype(np.float32) - 0.5, cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE)
    ratio = _signed_area(src, w.tris) / np.where(np.abs(w.frame_area) > 1e-9, w.frame_area, 1e-9)
    ok_tri = ratio > FOLD_RATIO * np.median(ratio[ratio > 0]) if (ratio > 0).any() else ratio > 0
    seen = inside & ok_tri[np.maximum(w.simplex, 0)] & (xy[..., 0] >= 0) & (xy[..., 0] < wd) \
        & (xy[..., 1] >= 0) & (xy[..., 1] < h)
    return np.clip(img, 0, 1), seen


def darkness(frame_rgb, skin_srgb) -> np.ndarray:
    """(FRAME, FRAME) 0..1: how much darker than the face's own skin each pixel is, relative (1 - L* / L*skin)."""
    L = skin._lab(frame_rgb)[..., 0]
    Ls = float(skin._lab(np.asarray(skin_srgb, float))[0])
    return np.clip(1.0 - L / max(Ls, 1.0), 0.0, 1.0)


def frame_polygon(points_frame, idx) -> np.ndarray:
    """(FRAME, FRAME) bool: the polygon through frame points `idx`."""
    import cv2
    m = np.zeros((FRAME, FRAME), np.uint8)
    cv2.fillPoly(m, [np.round(np.asarray(points_frame)[list(idx)] * 4).astype(np.int32)], 1, shift=2)
    return m.astype(bool)


def _hairness(d, ramp):
    from .styles import _smoothstep
    return _smoothstep(ramp[0], ramp[1], d)


@dataclass
class Catalogue:
    """tools\\make_catalogue_styles.py's maps: darkness in the face frame (0..1) of every option as the game draws it."""
    fh_keys: np.ndarray           # (N, 2) facial hair (style, length); length -1: the style has no length
    fh_maps: np.ndarray           # (N, FRAME, FRAME) float32 darkness
    fh_base: np.ndarray           # (FRAME, FRAME) the clean-shaven head
    fh_points: np.ndarray         # (478, 2) the catalogue head's points in the frame (facial hair pass)
    brow_keys: np.ndarray         # (17,) brow styles 0..16
    brow_maps: np.ndarray
    brow_base: np.ndarray         # no eyebrows (style 17)
    brow_points: np.ndarray       # (478, 2) the same, eyebrow pass
    fh_anchor_idx: np.ndarray     # the face points the warp follows, facial hair pass (anchor_pairs)
    brow_anchor_idx: np.ndarray   # the same, eyebrow pass
    hair_values: np.ndarray       # (M,) hair styles shot (98 and 100 are not offered on a male body)
    hair_feats: np.ndarray        # (M, 4) side view: top, back, volume, cover (make_catalogue_styles.py)
    zones: dict                   # name -> (FRAME, FRAME) bool, catalogue_zones
    past_jaw: np.ndarray = None   # (N,) hair each facial hair option adds past the jaw outline (mean of the hair map)
    cache: dict = field(default_factory=dict)   # hair maps on the beard zone per FH_RAMP (_beard_arrays)


@lru_cache(maxsize=2)
def _load_catalogue(path: str) -> Catalogue:
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    f = lambda a: a.astype(np.float32) / 255.0                       # noqa: E731
    cat = Catalogue(d['fh_keys'].astype(int), f(d['fh_maps']), f(d['fh_base']), d['fh_points'],
                    d['brow_keys'].astype(int), f(d['brow_maps']), f(d['brow_base']), d['brow_points'],
                    d['fh_anchor_idx'].astype(int), d['brow_anchor_idx'].astype(int),
                    d['hair_values'].astype(int), d['hair_feats'].astype(float), {})
    cat.zones.update(catalogue_zones(cat))
    added = np.clip(_hairness(cat.fh_maps, FH_RAMP) - _hairness(cat.fh_base, FH_RAMP), 0.0, None)
    cat.past_jaw = added[:, cat.zones['past_jaw']].mean(1)
    return cat


def load_catalogue(path: Path = None) -> Catalogue:
    """The in-game catalogue maps (CATALOGUE, data\\catalogue_styles.npz, by default). FileNotFoundError if missing."""
    path = CATALOGUE if path is None else path
    if not Path(path).is_file():
        raise FileNotFoundError(f'{path} is missing: run tools\\make_catalogue_styles.py')
    return _load_catalogue(str(path))


MOUSTACHE_POLY = (98, 2, 327, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185, 61)
CHIN_POLY = (61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136)
LIPS_OUTER = (61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185)
SMILE_POLY = ((129, 203, 206, 216, 61, 57, 212, 207, 205, 36), (358, 423, 426, 436, 291, 287, 432, 427, 425, 266))
NOSE_Y_POINT, MOUTH_Y_POINT = 2, 17


def catalogue_zones(cat: Catalogue) -> dict:
    """Zones of the face frame from the catalogue head's points: moustache, chin, jaw (the rest of the face below the
    nose), past_jaw (between the face outline and
    the outline scaled by PAST_JAW_SCALE, below the lower lip), holes (eyes, lips:
    never compared), smile (the folds from the nose to the mouth corners, which a smile darkens), beard / brow (where
    any option draws)."""
    import cv2
    p = cat.fh_points
    oval = frame_polygon(p, FACE_OVAL)
    rows = np.arange(FRAME)[:, None] * np.ones((1, FRAME))
    moustache = frame_polygon(p, MOUSTACHE_POLY)
    lips = frame_polygon(p, LIPS_OUTER)
    chin = frame_polygon(p, CHIN_POLY) & ~lips
    jaw = oval & (rows > p[NOSE_Y_POINT, 1]) & ~moustache & ~chin & ~lips
    o = p[list(FACE_OVAL)]
    ring = frame_polygon(o.mean(0) + PAST_JAW_SCALE * (o - o.mean(0)), range(len(FACE_OVAL)))
    past = ring & ~oval & (rows > p[MOUTH_Y_POINT, 1])
    holes = lips | frame_polygon(p, EYES[0]) | frame_polygon(p, EYES[1])
    smile = frame_polygon(p, SMILE_POLY[0]) | frame_polygon(p, SMILE_POLY[1])
    k = np.ones((5, 5), np.uint8)
    smile = cv2.dilate(smile.astype(np.uint8), k).astype(bool)
    beard = cv2.dilate(((_hairness(cat.fh_maps, FH_RAMP) - _hairness(cat.fh_base, FH_RAMP)).max(0) > 0.1)
                       .astype(np.uint8), k).astype(bool) & ~holes
    brow = cv2.dilate(((_hairness(cat.brow_maps, BROW_RAMP) - _hairness(cat.brow_base, BROW_RAMP)).max(0) > 0.1)
                      .astype(np.uint8), k).astype(bool) & ~holes
    return {'moustache': moustache, 'chin': chin, 'jaw': jaw, 'past_jaw': past, 'holes': holes, 'smile': smile,
            'beard': beard, 'brow': brow}


@dataclass
class FaceFrame:
    """A photo in the face frame: darkness against its own skin (darkness), where it is seen and how much it counts
    (weight: unseen, eyes and lips 0; the smile folds discounted by the smile), for the facial hair and brow passes;
    photo_frame also keeps the frame pictures (sRGB 0..1) and the cheek skin for lookdetect's features."""
    fh_dark: np.ndarray
    fh_weight: np.ndarray
    brow_dark: np.ndarray
    brow_weight: np.ndarray
    smile: float
    fh_rgb: np.ndarray = None
    brow_rgb: np.ndarray = None
    skin: np.ndarray = None


def smile_amount(points, scores=None) -> float:
    """0..1: MediaPipe's mouthSmile scores when given, else the mouth's width against the eyes' (0 at the catalogue
    head's 0.57 of the eye-corner distance, 1 at 0.77)."""
    if scores:
        return float(np.clip(max(scores.get('mouthSmileLeft', 0.0), scores.get('mouthSmileRight', 0.0)), 0, 1))
    p = np.asarray(points, float)
    r = np.linalg.norm(p[61, :2] - p[291, :2]) / max(np.linalg.norm(p[33, :2] - p[263, :2]), 1e-6)
    return float(np.clip((r - 0.57) / 0.2, 0.0, 1.0))


def photo_frame(rgb, points, cat: Catalogue, scores=None) -> FaceFrame:
    """The photo laid into the catalogue's face frame (both passes), with its darkness against its own cheek skin."""
    sk = skin.photo_skin(rgb, points)
    smile = smile_amount(points, scores)
    out, imgs = [], []
    for frame_points, idx in ((cat.fh_points, cat.fh_anchor_idx), (cat.brow_points, cat.brow_anchor_idx)):
        img, seen = to_frame(rgb, points, frame_points, idx)
        w = seen * ~cat.zones['holes'] * (1.0 - SMILE_DISCOUNT * smile * cat.zones['smile'])
        out += [darkness(img, sk), w.astype(np.float32)]
        imgs.append(img.astype(np.float32))
    return FaceFrame(*out, smile, imgs[0], imgs[1], np.asarray(sk, float))


# ---- choices against the catalogue --------------------------------------------------------------------------------------

@dataclass
class Choice:
    value: tuple                  # facial hair (style, length) / (brow,) / (hair,); (0, 0) / (0,) = none
    how: str
    ranking: list                 # [(value, score)] best first (lower is better)


def _beard_arrays(face: FaceFrame, cat: Catalogue) -> tuple:
    """(H, W, R (N, n), R0, past) on the beard zone's n pixels: the photo's hair map and weight, every option's and the
    clean head's hair maps, and how much darker than the clean head the photo is past the jaw (weighted mean)."""
    z = cat.zones
    b = z['beard']
    H = _hairness(face.fh_dark[b], FH_RAMP).astype(np.float32)
    W = face.fh_weight[b].astype(np.float32)
    key = ('beard', tuple(FH_RAMP))
    if key not in cat.cache:
        cat.cache[key] = (_hairness(cat.fh_maps[:, b], FH_RAMP).astype(np.float32),
                          _hairness(cat.fh_base[b], FH_RAMP).astype(np.float32))
    R, R0 = cat.cache[key]
    pj = z['past_jaw']
    Wp = face.fh_weight[pj]
    excess = np.clip(_hairness(face.fh_dark[pj], FH_RAMP) - _hairness(cat.fh_base[pj], FH_RAMP), 0, None)
    return H, W, R, R0, float(Wp @ excess / max(Wp.sum(), 1.0))


def facial_hair_scores(face: FaceFrame, cat: Catalogue) -> tuple:
    """(E (N,), E_none, past-jaw evidence): squared error of every catalogue option's hair map against the photo's in
    the beard zone, the clean-shaven head's, and how much darker than the clean head the photo is past the jaw."""
    H, W, R, R0, past = _beard_arrays(face, cat)
    return ((H[None] - R) ** 2) @ W, float(W @ (H - R0) ** 2), past


def choose_facial_hair(face: FaceFrame, cat: Catalogue, body: str = 'male') -> Choice:
    """Up to FH_LAYERS catalogue options (style, length) whose drawn hair together (the union: per-pixel max of their
    hair maps) best matches the photo's; value = the layers, () = clean shaven. Clean shaven unless the best single
    option lowers the error against the clean head by BEARD_GAIN and the photo is darker where it draws
    (BEARD_SHOWN); each further layer must lower it by LAYER_GAIN more
    (of the clean head's error), so one layer wins when it is enough. An option growing past the jaw outline
    (PAST_DRAWN: strand beards, most Full lengths) only when the photo's hair does too (PAST_SEEN); at most one strand
    beard (a style with no length but 73 Stubble); a style once. ranking: the single options, best first."""
    H, W, R, R0, past = _beard_arrays(face, cat)
    e = ((H[None] - R) ** 2) @ W
    e0 = float(W @ (H - R0) ** 2)
    allowed = (cat.past_jaw < PAST_DRAWN) | (past >= PAST_SEEN)
    keys = [tuple(int(v) for v in k) for k in cat.fh_keys]
    strand = np.array([ln < 0 and st != STUBBLE_STYLE for st, ln in keys])
    order = [i for i in np.argsort(e) if allowed[i]]
    ranking = sorted([((), e0)] + [(((keys[i][0], max(keys[i][1], 0)),), float(e[i])) for i in order],
                     key=lambda r: r[1])
    if body != 'male':
        return Choice((), 'a female body: no facial hair', ranking)
    best = order[0]
    gain = (e0 - e[best]) / max(e0, 1e-9)
    if gain < BEARD_GAIN:
        return Choice((), f'clean shaven: the best style lowers the error by {gain:.0%}, under {BEARD_GAIN:.0%}',
                      ranking)
    drawn = (R[best] - R0) > 0.25                               # where the style itself draws hair
    shown = float(W[drawn] @ (H - R0)[drawn] / max(W[drawn].sum(), 1e-9)) if drawn.any() else 0.0
    if shown < BEARD_SHOWN:
        return Choice((), f'clean shaven: the photo is only {shown:.2f} darker than the clean head where the best '
                          f'style draws, under {BEARD_SHOWN}', ranking)
    chosen, union, err = [best], R[best], float(e[best])
    while len(chosen) < FH_LAYERS:
        ok = allowed.copy()
        ok[[i for i in range(len(keys)) if keys[i][0] in {keys[c][0] for c in chosen}]] = False
        if strand[chosen].any():
            ok &= ~strand
        if not ok.any():
            break
        cand = np.nonzero(ok)[0]
        eu = ((H[None] - np.maximum(union[None], R[cand])) ** 2) @ W
        j = int(np.argmin(eu))
        if (err - eu[j]) / max(e0, 1e-9) < LAYER_GAIN:
            break
        chosen.append(int(cand[j]))
        union, err = np.maximum(union, R[cand[j]]), float(eu[j])
    layers = tuple((keys[i][0], max(keys[i][1], 0)) for i in chosen)
    return Choice(layers, f'{len(layers)} layer(s) lower the error by {(e0 - err) / max(e0, 1e-9):.0%} '
                          f'(past the jaw {past:.2f})', ranking)


FH_STRENGTH = (0.3, 2.0)          # an option's drawn hair may be fitted at this range of strengths (choose_in_family)


def facial_hair_fit_scores(face: FaceFrame, cat: Catalogue) -> tuple:
    """(E (N,), E_none): squared error, in the beard zone, of every option's added hair over the clean head fitted at
    its best strength (FH_STRENGTH) to what the photo adds, and the clean head's. Task T2: within a family the plain
    error (facial_hair_scores) favours the sparsest style whatever the photo (the photo's hair is fainter than the
    renders'). Chosen on the train + validation game-labelled players only (their layer-1 styles,
    evidence\\v2-lookdetect\\infamily_choose_l1.txt): with the roster prior (family_ranking, weight 0.02) fitted
    top-1 0.33 / top-3 0.62, plain error 0.21 / 0.62."""
    H, W, R, R0, _ = _beard_arrays(face, cat)
    A, X = R - R0, H - R0
    num = A @ (W * X)
    den = (A * A) @ W
    a = np.clip(num / np.maximum(den, 1e-9), *FH_STRENGTH)
    e0 = float((W * X * X).sum())
    return e0 - 2 * a * num + a * a * den, e0


# The roster prior inside a family (Task T2 fix rounds 1-2; FH_ROSTER = layer-1 counts, scored against each game-labelled
# player's layer-1 style, chosen on the train + validation players only, evidence\v2-lookdetect\infamily_choose.py ->
# infamily_choose_l1.txt: fitted strength with weight 0.02 had the best top-1 there, 0.33 (top-3 0.62, 24 players),
# against 0.08 without the prior and 0.21 for the plain error at the same weight; held-out test players, looked at
# once: top-1 0.10, top-3 0.50, median rank 2.5 (10 players)).
FH_PRIOR_WEIGHT = 0.02


def family_ranking(errors, styles, weight: float = FH_PRIOR_WEIGHT) -> list:
    """[(style, score)] best first: error over the family's best error, less `weight` x log of the style's share of
    the roster among these styles (FH_ROSTER, +1 each), as choose_brow."""
    e = np.asarray(errors, float)
    r = np.asarray([FH_ROSTER[s] for s in styles], float) + 1.0
    score = e / max(float(e.min()), 1e-9) - weight * np.log(r / r.sum())
    return [(int(styles[i]), float(score[i])) for i in np.argsort(score, kind='stable')]


def choose_in_family(face: FaceFrame, cat: Catalogue, family: str, length: int, families: dict = None) -> Choice:
    """The facial hair of a detected family (lookdetect: clean / stubble / moustache / chin / moustache_chin /
    short_beard / long_beard) at a detected length (0 Stubble, 1 Medium, 2 Full; a style without lengths is written
    at 0): the family's catalogue option (families: style -> family, lookdetect.FH_FAMILY by default) at that length
    whose drawn hair, fitted at its best strength, matches the photo's best (facial_hair_fit_scores), a near tie going
    to the style the roster wears more (family_ranking). clean -> no layer. moustache_chin when the table has no
    combined style: the best moustache and the best chin as two layers. ranking: the family's options, best first."""
    from .lookdetect import FH_FAMILY
    families = FH_FAMILY if families is None else families
    E, e0 = facial_hair_fit_scores(face, cat)
    keys = [tuple(int(v) for v in k) for k in cat.fh_keys]

    def best_of(fam):
        idx = [i for i, (st, ln) in enumerate(keys) if families.get(st) == fam and ln in (-1, length)]
        idx = idx or [i for i, (st, _) in enumerate(keys) if families.get(st) == fam]
        if not idx:
            return []
        ranked = family_ranking(E[idx], [keys[i][0] for i in idx], FH_PRIOR_WEIGHT)
        at = {keys[i][0]: (keys[i][0], max(keys[i][1], 0)) for i in idx}
        return [((at[st],), score) for st, score in ranked]

    if family == 'clean':
        return Choice((), 'clean shaven: the detector sees no facial hair', [((), e0)])
    ranking = best_of(family)
    if ranking:
        return Choice(ranking[0][0], f'the {family.replace("_", " ")} family\'s best catalogue style', ranking)
    if family == 'moustache_chin':
        m, c = best_of('moustache'), best_of('chin')
        if m and c:
            layers = (m[0][0][0], c[0][0][0])[:FH_LAYERS]
            return Choice(layers, 'moustache and chin: no combined style, the best of each as two layers',
                          [(layers, m[0][1] + c[0][1])])
    raise ValueError(f'no catalogue facial hair of family {family!r}')


BROW_BAND = (50, 95)              # frame rows of the brow band (the catalogue head's brows sit at rows 68..86) ...
BROW_BAND_COLS = (20, 268)        # ... and its columns
BROW_HAIR = 0.3                   # hair map over the browless head that counts as brow hair


def brow_area(cat: Catalogue) -> np.ndarray:
    """(17,) rendered hair area of each catalogue brow: per column, the darkness it adds over the browless head summed
    down the rows where it adds hair (BROW_HAIR on the hair map), i.e. darkness x height; mean over the columns where
    it draws at least 2 rows (lookdetect.BROW_CLASS)."""
    R0 = _hairness(cat.brow_base, BROW_RAMP)
    rows, cols = slice(*BROW_BAND), slice(*BROW_BAND_COLS)
    A = (_hairness(cat.brow_maps, BROW_RAMP) - R0)[:, rows, cols] > BROW_HAIR
    D = np.clip(cat.brow_maps - cat.brow_base, 0.0, None)[:, rows, cols]
    out = []
    for drawn, dark in zip(A, D):
        used = drawn.sum(0) >= 2
        out.append(float((dark * drawn).sum(0)[used].mean()) if used.any() else 0.0)
    return np.array(out)


def brow_classes(cat: Catalogue) -> dict:
    """{brow: 'thin' / 'medium' / 'thick'}: brow_area in three natural classes (the split of the sorted areas with the
    least squared spread inside the classes)."""
    a = brow_area(cat)
    order = np.argsort(a)
    v = a[order]
    best = None
    for i in range(1, len(v) - 1):
        for j in range(i + 1, len(v)):
            cost = sum(float(((g - g.mean()) ** 2).sum()) for g in (v[:i], v[i:j], v[j:]))
            if best is None or cost < best[0]:
                best = (cost, i, j)
    _, i, j = best
    return {int(cat.brow_keys[k]): 'thin' if r < i else 'medium' if r < j else 'thick' for r, k in enumerate(order)}


def choose_brow(face: FaceFrame, cat: Catalogue, allowed=None) -> Choice:
    """The male brow (0..16) whose drawn shape best matches the photo's brows: each catalogue brow's added darkness
    is fitted at its best strength (BROW_STRENGTH) to what the photo adds over the browless head, in the brow zone;
    score = that error over the best one's, less BROW_PRIOR_WEIGHT x log of how common the brow is among the game's
    own styled players (BROW_ROSTER): a near tie goes to the commoner brow. In practice the prior decides: on the
    held-out headshots (capped, brows in the brim's shade) every pick was 1, CAP_EBNormal2 (Task M2 report).
    allowed: the brows of the detected thickness class (lookdetect.BROW_CLASS, Task T2): the best-scoring of them.
    Without it, photo brows clearly thinner than the chosen style renders take a thinner style (BROW_THIN_RATIO,
    Task T1)."""
    H = _hairness(face.brow_dark, BROW_RAMP)
    W = face.brow_weight * cat.zones['brow']
    R0 = _hairness(cat.brow_base, BROW_RAMP)
    A = _hairness(cat.brow_maps, BROW_RAMP) - R0
    X = H - R0
    num = np.einsum('ij,nij->n', W * X, A)
    den = np.einsum('ij,nij->n', W, A * A)
    a = np.clip(num / np.maximum(den, 1e-9), *BROW_STRENGTH)
    e = (W * X * X).sum() - 2 * a * num + a * a * den
    roster = np.asarray(BROW_ROSTER, float)[cat.brow_keys]
    score = e / max(float(e.min()), 1e-9) - BROW_PRIOR_WEIGHT * np.log((roster + 1) / (roster.sum() + len(roster)))
    order = np.argsort(score)
    ranking = [((int(cat.brow_keys[i]),), float(score[i])) for i in order]
    if allowed is not None:
        inside = [r for r in ranking if r[0][0] in set(allowed)]
        if not inside:
            raise ValueError(f'no catalogue brow among {sorted(allowed)}')
        i = list(cat.brow_keys).index(inside[0][0][0])
        return Choice(inside[0][0], f'strength {a[i]:.2f}', inside)
    how = f'strength {a[order[0]]:.2f}'
    thick = brow_thickness(cat, W)
    photo = float((((H - R0) > BROW_THICK_HAIR) * W).sum() / max(float(W.sum()), 1e-9))
    chosen = int(order[0])
    if photo < BROW_THIN_RATIO * thick[chosen]:
        cand = [i for i in order[:BROW_THIN_PICK]
                if score[i] <= score[chosen] + BROW_THIN_MARGIN and thick[i] < thick[chosen]]
        if cand:
            thinnest = min(cand, key=lambda i: thick[i])
            how += (f'; thin brows ({photo:.3f} of the zone against {thick[chosen]:.3f} drawn): '
                    f'{int(cat.brow_keys[thinnest])}, the thinnest close runner-up')
            return Choice((int(cat.brow_keys[thinnest]),), how, ranking)
    return Choice(ranking[0][0], how, ranking)


def brow_thickness(cat: Catalogue, weight=None) -> np.ndarray:
    """(17,) share of the brow zone where each catalogue brow adds hair (hair map over BROW_THICK_HAIR) over the
    browless head, weighted by `weight` (the photo's brow weights, so photo and render are measured alike; None:
    the plain zone)."""
    z = cat.zones['brow']
    w = z.astype(float) if weight is None else np.asarray(weight, float) * z
    key = ('brow_added', tuple(BROW_RAMP), BROW_THICK_HAIR)
    if key not in cat.cache:
        added = _hairness(cat.brow_maps, BROW_RAMP) - _hairness(cat.brow_base, BROW_RAMP)
        cat.cache[key] = (added > BROW_THICK_HAIR).astype(np.float32)
    return np.einsum('nij,ij->n', cat.cache[key], w) / max(float(w.sum()), 1e-9)


# ---- hair style classes of the catalogue's side view -----------------------------------------------------------------
# Measured in eye-to-chin units (u) on the catalogue's side shots (make_catalogue_styles.py): top = how far the hair
# rises above the bald crown, back = how far it falls below the ear's bottom behind the ear, cover = share of the bald
# scalp it covers. hairdetect measures a photo's hair the same way from the front (crown and ear's bottom: its own
# calibrated crown_u and SIDE_EAR_U) and picks among the styles of its class (hairdetect.style_pool).

SIDE_CROWN_U = (SIDE_EYE_Y - 178) / (SIDE_CHIN_Y - SIDE_EYE_Y)
SIDE_EAR_U = (SIDE_EAR_BOTTOM_Y - SIDE_EYE_Y) / (SIDE_CHIN_Y - SIDE_EYE_Y)
HAIR_BALD_COVER = 0.25            # less of the scalp covered: bald
HAIR_BUZZ_TOP = 0.03              # no higher than this over the crown (u): a buzz cut
HAIR_MEDIUM_BACK = 0.25           # falling this far below the ear's bottom (u): medium
HAIR_LONG_BACK = 0.9              # this far: long
CAP_HAIR_CLASS = 'short'          # a cap hides the hair: CAP_HAIR_STYLE, a short style


def hair_class(top: float, back: float, cover: float) -> str:
    """bald / buzz / short / medium / long from silhouette numbers (u)."""
    if cover < HAIR_BALD_COVER:
        return 'bald'
    if back >= HAIR_LONG_BACK:
        return 'long'
    if back >= HAIR_MEDIUM_BACK:
        return 'medium'
    if top < HAIR_BUZZ_TOP:
        return 'buzz'
    return 'short'
