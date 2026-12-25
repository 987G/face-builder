"""Hair on a capless photo: where it is, whether a cap or hat covers the head, its colour and its amount / length class
(Face Scan v2, Task T3). Learned from CelebAMask-HQ's hand-drawn hair / hat / skin masks and CelebA's attributes
(tools\\train_hair.py -> facescan\\data\\hair_model.npz, gitignored; both datasets are for non-commercial research).

The photo is laid upright on a small face canvas (to_canvas: the eyes' outer corners CANVAS_D px apart, the same for
every photo, like the catalogue's face frame); every canvas pixel gets a few numbers (pixel_features: its colour, its
colour against the photo's own cheek skin and against the background, local texture, where it sits against the face
outline and the brows), and two small per-pixel classifiers (the second also reads the first one's blurred answers
around the pixel) say other / skin / hair / hat. From the hair mask:
- capped: enough of the crown band above the forehead is hat (HairModel.cap_share, chosen on validation);
- colour: the median photo colour of the hair pixels (read_hair), mapped to the game's hair colour by a hair-specific
  photo -> render map (HairModel.colour_map, lookcolour.pick takes the render target);
- geometry (hair_geometry) -> amount (bald / receding / full, a small classifier trained on CelebA's Bald and
  Receding_Hairline), bangs (CelebA's Bangs) and length (buzz / short / medium / long from how far the hair rises over the
  crown and falls below the ears), then a style: the roster's commonest styles of the class (style_pool,
  HAIR_ROSTER), the catalogue's side silhouettes breaking near ties (choose_style).
"""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import skin

MODEL = Path(__file__).resolve().parent / 'data' / 'hair_model.npz'

# ---- the face canvas ----------------------------------------------------------------------------------------------------
CANVAS_D = 40.0                   # px between the eyes' outer corners on the canvas
CANVAS_W, CANVAS_H = 160, 200     # 4 x 5 eye-corner distances
CANVAS_EYES = (80.0, 72.0)        # the eyes' outer corners' midpoint (1.8 distances from the top)
EYE_OUTER = (33, 263)
FACE_OVAL = (10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176,
             149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109)
BROW_TOP = (70, 63, 105, 66, 107, 336, 296, 334, 293, 300)
CHIN = 152
PIXEL_CLASSES = ('other', 'skin', 'hair', 'hat')
CORNER = 0.5                      # background: the canvas's top corners, this many eye distances square


def canvas_affine(points) -> np.ndarray:
    """(2, 3) picture pixels -> canvas pixels (similarity by the eyes' outer corners)."""
    p = np.asarray(points, float)
    a, b = p[EYE_OUTER[0], :2], p[EYE_OUTER[1], :2]
    v = b - a
    s = CANVAS_D / max(float(np.hypot(*v)), 1e-6)
    ang = -np.arctan2(v[1], v[0])
    r = s * np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    return np.hstack([r, (np.array(CANVAS_EYES) - r @ ((a + b) / 2))[:, None]])


@dataclass
class Canvas:
    rgb: np.ndarray               # (H, W, 3) float32 sRGB 0..1
    seen: np.ndarray              # (H, W) bool: inside the picture
    q: np.ndarray                 # (478, 2) the face points on the canvas
    skin: np.ndarray              # (3,) the photo's cheek skin, sRGB 0..1 (skin.photo_skin)
    m: np.ndarray                 # (2, 3) picture -> canvas


def to_canvas(rgb, points, skin_srgb=None) -> Canvas:
    """The photo (uint8 RGB) laid upright on the face canvas (area resampling); pixels outside the picture are unseen."""
    import cv2
    rgb = np.ascontiguousarray(rgb, np.uint8)
    m = canvas_affine(points)
    img = cv2.warpAffine(rgb, m, (CANVAS_W, CANVAS_H), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
    seen = cv2.warpAffine(np.full(rgb.shape[:2], 255, np.uint8), m, (CANVAS_W, CANVAS_H), flags=cv2.INTER_AREA,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 200
    p = np.asarray(points, float)
    q = p[:, :2] @ m[:, :2].T + m[:, 2]
    sk = skin.photo_skin(rgb, p) if skin_srgb is None else np.asarray(skin_srgb, float)
    return Canvas(img.astype(np.float32) / 255.0, seen, q.astype(np.float32), np.asarray(sk, float), m)


def warp_labels(label, m) -> np.ndarray:
    """A label picture (picture pixels) on the canvas (nearest)."""
    import cv2
    return cv2.warpAffine(np.ascontiguousarray(label, np.uint8), m, (CANVAS_W, CANVAS_H), flags=cv2.INTER_NEAREST,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def _polygon(q, idx) -> np.ndarray:
    import cv2
    out = np.zeros((CANVAS_H, CANVAS_W), np.uint8)
    cv2.fillPoly(out, [np.round(np.asarray(q)[list(idx)] * 4).astype(np.int32)], 1, shift=2)
    return out.astype(bool)


def _signed_distance(inside) -> np.ndarray:
    """Distance (canvas px) to the region's edge: positive outside, negative inside."""
    import cv2
    a = inside.astype(np.uint8)
    out = cv2.distanceTransform(1 - a, cv2.DIST_L2, 3)
    inn = cv2.distanceTransform(a, cv2.DIST_L2, 3)
    return out - inn


def _local_std(L, sigma) -> np.ndarray:
    import cv2
    m = cv2.GaussianBlur(L, (0, 0), sigma)
    m2 = cv2.GaussianBlur(L * L, (0, 0), sigma)
    return np.sqrt(np.maximum(m2 - m * m, 0.0))


def background_lab(lab, seen) -> np.ndarray:
    """(3,) CIELAB of the background: the median of the canvas's seen top corners (else of its seen outer ring)."""
    c = int(CORNER * CANVAS_D)
    corner = np.zeros_like(seen)
    corner[:c, :c] = corner[:c, -c:] = True
    sel = corner & seen
    if sel.sum() < 10:
        ring = np.ones_like(seen)
        ring[4:-4, 4:-4] = False
        sel = ring & seen
    if sel.sum() < 10:
        sel = seen
    return np.median(lab[sel], 0) if sel.any() else np.array([50.0, 0.0, 0.0])


FEATURE_NAMES = ('L', 'a', 'b', 'L_blur', 'a_blur', 'b_blur', 'dL_skin', 'da_skin', 'db_skin', 'dL_bg', 'da_bg',
                 'db_bg', 'dE_skin', 'dE_bg', 'x', 'y', 'oval', 'over_brow', 'tex_fine', 'tex_wide')


def pixel_features(cv: Canvas) -> np.ndarray:
    """(H * W, F) float32 per canvas pixel (FEATURE_NAMES): colour (CIELAB, and blurred by 3 px), against the cheek skin
    and the background, x across from the eyes' midpoint and y down from it (eye distances), the distance outside
    the face outline and above the brows' top (eye distances), local L* contrast at 1 and 3 px."""
    import cv2
    lab = skin._lab(cv.rgb.astype(float)).astype(np.float32)
    blur = cv2.GaussianBlur(lab, (0, 0), 3.0)
    sk = skin._lab(cv.skin).astype(np.float32)
    bg = background_lab(lab, cv.seen).astype(np.float32)
    ds, db = lab - sk, lab - bg
    yy, xx = np.mgrid[0:CANVAS_H, 0:CANVAS_W].astype(np.float32) + 0.5
    x = (xx - CANVAS_EYES[0]) / CANVAS_D
    y = (yy - CANVAS_EYES[1]) / CANVAS_D
    oval = _signed_distance(_polygon(cv.q, FACE_OVAL)) / CANVAS_D
    brow_y = float(np.asarray(cv.q)[list(BROW_TOP), 1].min())
    over = (brow_y - yy) / CANVAS_D
    L = lab[..., 0]
    f = np.concatenate([lab, blur, ds, db, np.linalg.norm(ds, axis=-1)[..., None],
                        np.linalg.norm(db, axis=-1)[..., None], x[..., None], y[..., None], oval[..., None],
                        over[..., None], _local_std(L, 1.0)[..., None], _local_std(L, 3.0)[..., None]], -1)
    return f.reshape(-1, len(FEATURE_NAMES)).astype(np.float32)


def context_features(P) -> np.ndarray:
    """(H * W, 2K) the first classifier's class probabilities P (H, W, K) blurred by 2 and 6 px (what is around)."""
    import cv2
    P = np.ascontiguousarray(P, np.float32)
    return np.concatenate([cv2.GaussianBlur(P, (0, 0), 2.0), cv2.GaussianBlur(P, (0, 0), 6.0)], -1) \
        .reshape(-1, 2 * P.shape[-1])


# ---- hair geometry ------------------------------------------------------------------------------------------------------
# Measured on a hair mask in the canvas, in eye-to-chin units (u, as the catalogue's side view): crown = crown_u above
# the eyes (HairModel.crown_u: the median top of the bald scalp on CelebAMask-HQ's bald training men); the ear's bottom
# catalogue_match.SIDE_EAR_U below them (read off the catalogue's bald side shot).

GEOMETRY_NAMES = ('top', 'hairline', 'cover', 'forehead', 'band_1', 'band_2', 'band_3', 'band_4', 'band_5', 'back',
                  'side', 'area', 'crown_seen')


def _frame(q, crown_u):
    q = np.asarray(q, float)
    eye_y = float(q[list(EYE_OUTER), 1].mean())
    u = max(float(q[CHIN, 1]) - eye_y, 1.0)
    xa, xb = sorted(q[list(EYE_OUTER), 0])
    brow_y = float(q[list(BROW_TOP), 1].min())
    return eye_y, u, xa, xb, brow_y, eye_y - crown_u * u


def _rows(a, b):
    return slice(int(np.clip(round(a), 0, CANVAS_H)), int(np.clip(round(b), 0, CANVAS_H)))


def _cols(a, b):
    return slice(int(np.clip(round(a), 0, CANVAS_W)), int(np.clip(round(b), 0, CANVAS_W)))


def _share(m, rows, cols) -> float:
    part = m[rows, cols]
    return float(part.mean()) if part.size else 0.0


def hair_geometry(hair, seen, q, crown_u: float) -> np.ndarray:
    """(len(GEOMETRY_NAMES),) of a hair mask (H, W) bool on the canvas (seen: inside the picture; q: canvas points):
    top = how far the hair rises over the crown (first row across the eyes' span that is mostly hair; -1 when none);
    hairline = how far above the brows' top the hair starts in the middle of the forehead (2 when none);
    cover = share of hair between the crown and the brows; forehead = share of the band just over the brows (bangs);
    band_1..5 = shares of five columns across the forehead-to-temple band (a receding hairline leaves the temples bare);
    back = how far the hair beside the face falls below the ear's bottom (-1 when none: catalogue_match.photo_hair's
    measure); side = share of hair beside the face at ear height; area = hair area / u^2; crown_seen = share of the
    band over the crown inside the picture."""
    from .catalogue_match import SIDE_EAR_U
    hair = np.asarray(hair, bool) & np.asarray(seen, bool)
    eye_y, u, xa, xb, brow_y, crown_y = _frame(q, crown_u)
    span = _cols(xa, xb)
    mid = _cols(xa + 0.3 * (xb - xa), xb - 0.3 * (xb - xa))
    rows = hair[:, span].mean(1) > 0.5
    top = (crown_y - float(np.argmax(rows))) / u if rows.any() else -1.0
    above = hair[:int(np.clip(round(brow_y), 0, CANVAS_H)), mid].mean(1) > 0.5
    hairline = (brow_y - float(np.nonzero(above)[0].max())) / u if above.any() else 2.0
    cover = _share(hair, _rows(crown_y, brow_y - 0.1 * u), span)
    forehead = _share(hair, _rows(brow_y - 0.3 * u, brow_y - 0.05 * u), mid)
    edges = np.linspace(xa - 0.25 * (xb - xa), xb + 0.25 * (xb - xa), 6)
    band = [_share(hair, _rows(brow_y - 0.6 * u, brow_y - 0.1 * u), _cols(edges[k], edges[k + 1])) for k in range(5)]
    ox = np.asarray(q, float)[list(FACE_OVAL), 0]
    sides = np.zeros(CANVAS_W, bool)
    sides[_cols(ox.min() - 0.6 * CANVAS_D, ox.min() - 0.05 * CANVAS_D)] = True
    sides[_cols(ox.max() + 0.05 * CANVAS_D, ox.max() + 0.6 * CANVAS_D)] = True
    low = np.nonzero(hair[:, sides].mean(1) > 0.3)[0] if sides.any() else np.zeros(0, int)
    low = low[low > eye_y]
    back = (float(low.max()) - (eye_y + SIDE_EAR_U * u)) / u if len(low) else -1.0
    side = _share(hair[:, sides], _rows(eye_y - 0.3 * u, eye_y + SIDE_EAR_U * u), slice(None)) if sides.any() else 0.0
    crown_seen = _share(np.asarray(seen, bool), _rows(crown_y - 0.3 * u, crown_y), span)
    return np.array([top, hairline, cover, forehead, *band, back, side, hair.sum() / (u * u), crown_seen], float)


# ---- the model ----------------------------------------------------------------------------------------------------------

AMOUNTS = ('bald', 'receding', 'full')
LENGTHS = ('buzz', 'short', 'medium', 'long')
HAIR_CORE = 0.7                   # colour: hair pixels at least this sure, away from the mask's edge
COLOUR_MIN_PX = 30                # ... and at least this many of them, else no colour (both set before any prediction
                                  # was looked at, never tuned)
# Red hair: CelebA has no label for it, so the hair map (trained on black / brown / blond / gray) pulls ginger and auburn
# hair to a dark brown. A photo hair colour this saturated and this red has its render target replaced by the nearest of
# the game's red-ish values (HairModel.red_lab: the catalogue hair colours of train_hair's render category 'red',
# a* >= 11, a* >= b* / 2, L* >= 20). Set by eye on CelebAMask-HQ training + validation men only (T3 fix round 1,
# evidence\v2-hair\red_rules.py, red_rule_catches*.jpg): the photo's hair colour cannot tell ginger hair from brown
# hair under warm light (hue 46-55 deg, chroma 30-52 for both; against the cheek skin no better, red_skin.py), so the
# first rule (chroma 28, hue 30-55) caught 40 training + validation men, mostly warm-lit brown and blond. Only hue up to
# 45 deg with chroma 35 keeps clear of them: it catches one of those men, a true redhead (15367); auburn under that hue
# stays brown.
RED_CHROMA, RED_HUE, RED_MIN_L = 35.0, (30.0, 45.0), 25.0


def reddish(lab) -> bool:
    """Photo hair CIELAB clearly ginger / auburn (RED_CHROMA, RED_HUE in degrees, RED_MIN_L)."""
    L, a, b = (float(v) for v in np.asarray(lab, float)[:3])
    hue = float(np.degrees(np.arctan2(b, a)))
    return bool(np.hypot(a, b) >= RED_CHROMA and RED_HUE[0] <= hue <= RED_HUE[1] and L >= RED_MIN_L)


def red_target(render_lab, red_lab) -> np.ndarray:
    """The red-ish render colour (a row of red_lab (N, 3)) nearest the render target."""
    red_lab = np.asarray(red_lab, float)
    return red_lab[int(np.argmin(np.linalg.norm(red_lab - np.asarray(render_lab, float)[:3], axis=1)))].copy()


@dataclass
class HairModel:
    """tools\\train_hair.py's model (see the module notes)."""
    stage1: object                # lookdetect.Detector over pixel_features -> PIXEL_CLASSES
    stage2: object                # ... over pixel_features + context_features of stage 1
    amount: object                # Detector over hair_geometry -> AMOUNTS
    bangs: object                 # Detector over hair_geometry -> ('no', 'yes')
    colour_map: object            # lookcolour.ColourMap: photo hair CIELAB -> render hair CIELAB
    crown_u: float
    cap_share: float              # capped when this share of the crown band is hat
    buzz_top: float               # rise over the crown under this (u): buzz
    medium_back: float            # hair beside the face falling this far below the ear's bottom (u): medium
    long_back: float              # ... this far: long
    brim_length: float = 0.0      # 1: under a cap, medium / long hair seen below the brim sets the class; 0: always
                                  # short (chosen on validation hat wearers by train_hair rest, T3 fix round 1)
    red_lab: np.ndarray = None    # (N, 3) the game's red-ish hair render colours (reddish photo hair, red_target)
    notes: dict = field(default_factory=dict)

    def to_arrays(self) -> dict:
        out = {'features_hash': np.array(feature_fingerprint())}
        for name in ('stage1', 'stage2', 'amount', 'bangs'):
            out.update(getattr(self, name).to_arrays(name))
        out.update(self.colour_map.to_arrays('hair_seen'))
        for name in SCALARS:
            out[name] = np.float64(getattr(self, name))
        out['red_lab'] = np.asarray(self.red_lab, float)
        return out

    @classmethod
    def from_arrays(cls, z) -> 'HairModel':
        from .lookcolour import ColourMap
        from .lookdetect import Detector
        files = getattr(z, 'files', z)
        if 'features_hash' not in files or str(z['features_hash']) != feature_fingerprint():
            raise FileNotFoundError(f'{MODEL} was made for other hair code: run tools\\train_hair.py again')
        dets = {name: Detector.from_arrays(z, name) for name in ('stage1', 'stage2', 'amount', 'bangs')}
        return cls(**dets, colour_map=ColourMap.from_arrays(z, 'hair_seen'),
                   **{name: float(z[name]) for name in SCALARS}, red_lab=np.asarray(z['red_lab'], float))


SCALARS = ('crown_u', 'cap_share', 'buzz_top', 'medium_back', 'long_back', 'brim_length')


def feature_fingerprint() -> str:
    """16 hex digits over the source of everything that turns a photo into the model's inputs (canvas, pixel and
    context features, geometry, cap band, hair colour) and their constants: a model trained on other code is refused."""
    import hashlib
    import inspect
    from . import catalogue_match
    h = hashlib.sha256()
    for fn in (canvas_affine, to_canvas, _polygon, _signed_distance, _local_std, background_lab, pixel_features,
               context_features, _frame, _rows, _cols, _share, hair_geometry, pixel_proba, crown_band, cap_share,
               hair_mask, hair_colour, skin._lab, skin.to_linear, skin.photo_skin):
        h.update(inspect.getsource(fn).encode())
    h.update(repr((CANVAS_D, CANVAS_W, CANVAS_H, CANVAS_EYES, EYE_OUTER, FACE_OVAL, BROW_TOP, CHIN, PIXEL_CLASSES,
                   CORNER, FEATURE_NAMES, GEOMETRY_NAMES, HAIR_CORE, COLOUR_MIN_PX, skin.CHEEK_POLYGONS,
                   skin.PHOTO_SKIN_TRIM, catalogue_match.SIDE_EAR_U)).encode())
    return h.hexdigest()[:16]


_loaded = {}


def load_model(path: Path = None) -> HairModel:
    """The trained hair model (MODEL by default; cached while the file is unchanged). FileNotFoundError when missing
    or made for other hair code."""
    path = Path(MODEL if path is None else path)
    if not path.is_file():
        raise FileNotFoundError(f'{path} is missing: run tools\\train_hair.py')
    st = path.stat()
    key = (str(path.resolve()), st.st_size, st.st_mtime_ns)
    if key not in _loaded:
        with np.load(path, allow_pickle=False) as z:
            _loaded[key] = HairModel.from_arrays({k: z[k] for k in z.files})
    return _loaded[key]


@dataclass
class HairReading:
    """What read_hair found on a photo."""
    proba: np.ndarray             # (H, W, 4) PIXEL_CLASSES probabilities on the canvas
    hair: np.ndarray              # (H, W) bool
    capped: bool
    cap_share: float              # share of the crown band that is hat
    colour: np.ndarray            # (3,) sRGB 0..1 median of the hair, or None (too little hair)
    render_lab: np.ndarray        # colour_map(colour): the render colour to look for, or None
    geometry: np.ndarray          # hair_geometry
    amount: str
    bangs: bool
    length: str
    hair_class: str               # bald / receding / buzz / short / medium / long (+ '+bangs')
    proba_amount: np.ndarray = None
    canvas: Canvas = None

    def note(self) -> str:
        if self.capped:
            return f'a cap or hat covers the head ({self.cap_share:.0%} of the crown band is hat)'
        return (f'{self.hair_class} (amount {self.amount} {float(np.max(self.proba_amount)):.0%}, rise over the crown '
                f'{self.geometry[0]:.2f}, below the ears {self.geometry[9]:.2f})')


def pixel_proba(cv: Canvas, model: HairModel) -> np.ndarray:
    """(H, W, 4) PIXEL_CLASSES probabilities; unseen pixels are 'other'."""
    F = pixel_features(cv)
    P = None
    for stage in (model.stage1, model.stage2):
        X = F if P is None else np.hstack([F, context_features(P)])
        P = stage.proba(X).reshape(CANVAS_H, CANVAS_W, len(PIXEL_CLASSES)).astype(np.float32)
        P[~cv.seen] = (1.0, 0.0, 0.0, 0.0)
    return P


def crown_band(q, crown_u) -> tuple:
    """(rows, cols) of the band a cap covers: from a fifth of u over the crown down to a tenth of u over the brows,
    across the eyes' span."""
    eye_y, u, xa, xb, brow_y, crown_y = _frame(q, crown_u)
    return _rows(crown_y - 0.2 * u, brow_y - 0.1 * u), _cols(xa, xb)


def cap_share(P, seen, q, crown_u) -> float:
    """Share of the crown band's seen pixels whose likeliest class is hat."""
    rows, cols = crown_band(q, crown_u)
    hat = (np.argmax(P, -1) == PIXEL_CLASSES.index('hat'))[rows, cols]
    s = np.asarray(seen, bool)[rows, cols]
    return float(hat[s].mean()) if s.any() else 0.0


def hair_mask(P) -> np.ndarray:
    return np.argmax(P, -1) == PIXEL_CLASSES.index('hair')


def hair_colour(cv: Canvas, P) -> np.ndarray:
    """(3,) sRGB 0..1: the median canvas colour of the sure hair pixels away from the mask's edge, or None."""
    import cv2
    core = cv2.erode((P[..., PIXEL_CLASSES.index('hair')] >= HAIR_CORE).astype(np.uint8), np.ones((3, 3), np.uint8))
    core = core.astype(bool) & cv.seen
    if core.sum() < COLOUR_MIN_PX:
        return None
    return np.median(cv.rgb[core].astype(float), 0)


def length_class(geometry, model: HairModel) -> str:
    top, back = geometry[0], geometry[9]
    if back >= model.long_back:
        return 'long'
    if back >= model.medium_back:
        return 'medium'
    return 'buzz' if top < model.buzz_top else 'short'


def read_hair(rgb, points, model: HairModel) -> HairReading:
    """The hair of a photo (uint8 RGB, MediaPipe points in pixels): see the module notes."""
    from .lookcolour import _lab
    cv = to_canvas(rgb, points)
    P = pixel_proba(cv, model)
    share = cap_share(P, cv.seen, cv.q, model.crown_u)
    hair = hair_mask(P)
    g = hair_geometry(hair, cv.seen, cv.q, model.crown_u)
    pa = model.amount.proba(g)[0]
    amount = AMOUNTS[int(np.argmax(pa))]
    bangs = amount == 'full' and model.bangs.call(g)[0] == 'yes'
    length = length_class(g, model)
    capped = share >= model.cap_share
    if capped:                                       # only the hair below the brim shows: its length (when the
        bangs = False                                # model trusts it, brim_length), else short
        cls = length if model.brim_length and length in ('medium', 'long') else 'short'
    else:
        cls = amount if amount != 'full' else length + ('+bangs' if bangs else '')
    colour = hair_colour(cv, P) if amount != 'bald' else None
    render = None if colour is None else model.colour_map(_lab(colour))[0]
    if render is not None and reddish(_lab(colour)):
        render = red_target(render, model.red_lab)
    return HairReading(P, hair, capped, share, colour, render, g, amount, bangs, length, cls, pa, cv)


def read_capless(reading: HairReading, model: HairModel) -> HairReading:
    """read_hair's reading again as a capless photo's, for a cap the word model overruled (hairwords.HairWords.capped;
    look check 4, fix round 1: dark hair or bangs over the forehead read as hat): the pixels whose likeliest class is
    hat count as hair (the mask; for the colour their probability is added to the hair's), and the geometry, amount,
    bangs (allowed again), length, class and colour are read from that hair as on a capless photo. cap_share stays the
    hair model's. A capless reading is returned as it is. (read_hair's own lines are not shared: its source is part of
    the word model's feature fingerprint.)"""
    from .lookcolour import _lab
    if not reading.capped:
        return reading
    cv, P = reading.canvas, reading.proba
    hi, ti = PIXEL_CLASSES.index('hair'), PIXEL_CLASSES.index('hat')
    hair = np.isin(np.argmax(P, -1), (hi, ti))
    merged = P.copy()
    merged[..., hi] += merged[..., ti]
    merged[..., ti] = 0.0
    g = hair_geometry(hair, cv.seen, cv.q, model.crown_u)
    pa = model.amount.proba(g)[0]
    amount = AMOUNTS[int(np.argmax(pa))]
    bangs = amount == 'full' and model.bangs.call(g)[0] == 'yes'
    length = length_class(g, model)
    cls = amount if amount != 'full' else length + ('+bangs' if bangs else '')
    colour = hair_colour(cv, merged) if amount != 'bald' else None
    render = None if colour is None else model.colour_map(_lab(colour))[0]
    if render is not None and reddish(_lab(colour)):
        render = red_target(render, model.red_lab)
    return HairReading(merged, hair, False, reading.cap_share, colour, render, g, amount, bangs, length, cls, pa, cv)


# ---- the game's hair style ----------------------------------------------------------------------------------------------
# hair styles 0..136 among the roster's 2,060 styled (generic-head) players (evidence\v2-hair\roster_hair.py on the
# career save copy evidence\v2-labels\save): the prior that decides inside a class
HAIR_ROSTER = (10, 12, 6, 37, 80, 4, 8, 35, 21, 8, 16, 8, 4, 14, 21, 11, 0, 10, 3, 3, 3, 4, 10, 0, 0, 3, 7, 9, 1, 9,
               8, 5, 2, 4, 1, 3, 8, 8, 2, 11, 60, 7, 5, 7, 5, 8, 10, 14, 7, 23, 9, 8, 1, 3, 21, 4, 9, 6, 7, 0,
               5, 1, 0, 14, 5, 12, 14, 0, 6, 10, 13, 3, 12, 5, 11, 10, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 7, 0,
               0, 0, 0, 0, 1, 2, 0, 1, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 6, 15, 1, 2, 0, 0, 43, 128, 71, 6, 19,
               1, 239, 14, 5, 21, 0, 26, 4, 0, 1, 34, 11, 240, 271, 56, 16, 72)
BALD_STYLES = (0, 1, 72)          # Full Bald, Shaved, Stubble
RECEDING_STYLES = (131, 16, 59)   # Short Receding, Balding, Receding Shaved
BANGS_STYLES = (7, 47, 50, 77, 87, 114, 125)   # Short Forward, Fade Short Forward, Hi Shaved Forward, Bangs Short,
                                  # Long Bangs, Broccoli Crop, Low Fade Messy Bangs: hair brushed down over the forehead
                                  # (T8: the editor's names, evidence\v2-capcolour\t8_styles.tsv)
# never in the plain classes' pools: styles that need a hair texture or a cut the photo path does not read (dreads,
# twists, locks, braids, afros, buns, ponytails, mohawks and hawks, curls, mullets, bobs, headbands, skull caps; by the
# editor's names, evidence\catalogue\hair_style\index.tsv); textured hair read by hairwords (Task T5) takes some of them
# through TEXTURE_POOLS
TEXTURE_STYLES = (17, 21, 22, 23, 24, 25, 26, 28, 29, 30, 31, 33, 34, 35, 36, 38, 40, 43, 44, 45, 46, 48, 49, 52, 54,
                  55, 56, 57, 58, 67, 71, 73, 75, 76, 78, 79, 80, 81, 82, 83, 84, 86, 89, 91, 92, 94, 95, 96, 97, 99,
                  102, 103, 104, 105, 106, 108, 109, 110, 111, 112, 113, 117, 118, 119, 122, 123, 135, 136)
ROSTER_TIE = 0.5                  # styles worn by at least this share of the class's commonest style's players are
                                  # near ties: the catalogue's side silhouette nearest the photo's decides among them
HAIR_CLASSES = ('bald', 'receding', 'buzz', 'short', 'medium', 'long')
# T8 fix round 1: textured styles whose side silhouette misreads their length, by eye on the catalogue renders
# (evidence\catalogue\hair_style, t8_styles.jpg): the side feature misses dreads hanging at the front and overreads a
# nape tail
LENGTH_BY_EYE = {40: 'short', 119: 'medium'}            # Twists (short top twists, a small nape tail); Dreads Medium
                                                        # Parted (dreads to the jaw)
SHORTER = {'long': 'medium', 'medium': 'short'}         # no male style of a length: the next length down


def style_length(value: int, feats) -> str:
    """A game style's length: LENGTH_BY_EYE, else its side silhouette (catalogue_match.hair_class)."""
    from .catalogue_match import hair_class as side_class
    return LENGTH_BY_EYE.get(int(value)) or side_class(feats[0], feats[1], feats[3])


def style_pool(hair_class: str, cat, tables, body: str = 'male', strict_length: bool = True) -> list:
    """[(style, roster count)] commonest first: the game styles of a photo class (hair_class, '+bangs' for hair over
    the forehead). bald / receding: BALD_STYLES / RECEDING_STYLES; else the catalogue styles whose side silhouette is
    of that length (catalogue_match.hair_class), never TEXTURE_STYLES, headbands or the other body's; with bangs the
    BANGS_STYLES of that length, else (T8) the plain styles of that length: the length always holds."""
    from .styles import HEADBANDS
    base, _, bangs = hair_class.partition('+')
    if base == 'bald':
        return sorted(((s, HAIR_ROSTER[s]) for s in BALD_STYLES), key=lambda t: -t[1])
    if base == 'receding':
        return sorted(((s, HAIR_ROSTER[s]) for s in RECEDING_STYLES), key=lambda t: -t[1])
    sex = {r['index']: r['sex'] for r in tables.hair}
    ok = {int(v): style_length(v, f) for v, f in zip(cat.hair_values, cat.hair_feats)
          if int(v) not in HEADBANDS and int(v) not in TEXTURE_STYLES and int(v) not in RECEDING_STYLES
          and (body == 'female' or sex.get(int(v)) != 'female')}
    if bangs and not strict_length:                      # before T8 (kept for its report): any length's fringe
        pool = [s for s in BANGS_STYLES if ok.get(s) == base] or [s for s in BANGS_STYLES if s in ok]
    elif bangs:                 # T8: a fringe style of the same length, else a plain one: never another length
        pool = [s for s in BANGS_STYLES if ok.get(s) == base] or [s for s, c in ok.items()
                                                                  if c == base and s not in BANGS_STYLES]
    else:
        pool = [s for s, c in ok.items() if c == base and s not in BANGS_STYLES]
    return sorted(((s, HAIR_ROSTER[s]) for s in pool), key=lambda t: (-t[1], t[0]))


# Textured hair (Task T5: hairwords reads the texture our labellers named) -> styles of that texture and length, chosen by
# eye on the catalogue's side renders (evidence\v2-capcolour\texture_candidates.jpg); the roster prior and the side
# silhouette choose inside a pool as for the plain classes. Braids are read as twists_or_dreads (2 labels).
TEXTURE_POOLS = {
    ('wavy', 'short'): (134, 63, 65),            # Short Wave Fade, Short Casual Wave, Short Parted Wave
    ('wavy', 'medium'): (116, 136, 101),         # Combed Back Waves, Wavy Burst Mullet, Pulled Wavy Mid
    ('wavy', 'long'): (115, 88),                 # Bro Flow, Long Flared
    ('curly', 'short'): (49, 46, 30, 73),        # Hi Fade Curls, Fade Short Curls, The Curl, Short Curls
    ('curly', 'medium'): (22, 57),               # Flowing Curly, Medium Wild Shag
    ('curly', 'long'): (123, 21),                # Long Curly Mane, Long Curly
    ('coily', 'short'): (117, 3, 49),            # Curly Fade, Short Tight, Hi Fade Curls
    ('coily', 'medium'): (36, 33, 34),           # The Nest, Fro Shag, The Fro
    ('coily', 'long'): (122, 34),                # Lions Mane, The Fro
    ('twists_or_dreads', 'short'): (40, 48),     # Twists, Flared Hi Twists
    ('twists_or_dreads', 'medium'): (54, 119, 135, 56, 55),   # Med Heavy Locks, Dreads Medium Parted, Thick Dreads
                                                               # Medium, Medium Small Dreads, Medium Dreads
    ('twists_or_dreads', 'long'): (75, 45, 35, 76),           # Thick Dreads, Dreads Bun, Dreads, Long Dreads
}


# Look check 8: locs, braids or twists hanging beside the face (locs.read) -> {style: how far it falls under the ear's
# bottom, eye-to-chin units}, the men's dreads whose ropes show from the front, by eye on the catalogue's renders
# (evidence\\v2-look8-locs\\game_locs_styles.jpg): Dreads Medium Parted (to the jaw), Thick Dreads Medium (to the neck),
# Dreads (to the shoulders and below). Left out: Twists and Flared Hi Twists (short tops), Dreads Bun and Med Heavy Locks
# (tied behind), Medium (Small) Dreads and Thick Dreads (same fall as 135, worn by fewer of the roster), Long Dreads
# (female).
LOCS_STYLES = {119: 0.1, 135: 0.6, 35: 1.15}


def locs_style(hang: float) -> int:
    """The LOCS_STYLES style whose fall is nearest to `hang` (locs.LocsReading.hang)."""
    return min(LOCS_STYLES, key=lambda s: abs(LOCS_STYLES[s] - float(hang)))


def choose_style(reading: HairReading, cat, tables, body: str = 'male') -> tuple:
    """(style, how, ranking [(style, distance)]): the commonest roster styles of the photo's class (style_pool, those
    within ROSTER_TIE of the commonest), the nearest catalogue side silhouette (rise over the crown, fall below the
    ears) deciding among them; Full Bald (0) counts as no hair at all."""
    return choose_style_for(reading.hair_class, 'straight', reading.geometry, cat, tables, body)


def choose_style_for(hair_class: str, texture: str, geometry, cat, tables, body: str = 'male',
                     strict_length: bool = True) -> tuple:
    """choose_style of a class and a texture (hairwords.TEXTURE_WORDS): wavy / curly / coily / twists_or_dreads hair
    of a short, medium or long class takes its TEXTURE_POOLS pool (bangs aside), T8: only the styles whose side
    silhouette is of that length (else style_pool's plain styles of the length); everything else style_pool.
    strict_length False: the rules before T8 (the T8 report only)."""
    base = hair_class.partition('+')[0]
    tex = TEXTURE_POOLS.get((texture, base))
    if tex:                     # T8: of the hair's length; fix round 1: and the body's (one body rule on every path)
        sex = {r['index']: r['sex'] for r in tables.hair}
        length = {int(v): style_length(v, f) for v, f in zip(cat.hair_values, cat.hair_feats)}
        tex = [s for s in tex if s in length and (body == 'female' or sex.get(s) != 'female')
               and (not strict_length or length[s] == base)]
    if tex:
        pool = sorted(((s, HAIR_ROSTER[s]) for s in tex), key=lambda t: (-t[1], t[0]))
    else:
        pool = style_pool(hair_class, cat, tables, body, strict_length)
        cls = hair_class
        while not pool and strict_length and cls.partition('+')[0] in SHORTER:   # none of the body's: shorter
            cls = SHORTER[cls.partition('+')[0]]
            pool = style_pool(cls, cat, tables, body, strict_length)
    if not pool:
        raise ValueError(f'no game hair style for the class {hair_class!r}')
    near = [s for s, n in pool if n >= ROSTER_TIE * pool[0][1]]
    feats = {int(v): f for v, f in zip(cat.hair_values, cat.hair_feats)}
    top, back = float(geometry[0]), float(geometry[9])
    hair_class = f'{texture} {base}' if tex else hair_class

    def dist(s):
        f = feats.get(s, (-1.0, -1.0)) if s else (-1.0, -1.0)
        return abs(f[0] - top) + abs(f[1] - back)
    ranking = sorted(((s, dist(s)) for s in near), key=lambda t: t[1])
    how = (f'{hair_class}: the commonest roster styles of the class '
           f'({", ".join(f"{s} ({n})" for s, n in pool[:3])}), the nearest side silhouette among '
           f'{", ".join(str(s) for s in near)}')
    return ranking[0][0], how, ranking
