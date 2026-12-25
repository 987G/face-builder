"""Skin tone (DESIGN.md 7.1 step 5): the scan's CSV colour records and the nearest of the game's own skin tones.

What the game does (atlas, game 1.0.20; sources in data/skin_options.json):
- f_70011c5330 parses face_scan.csv; label 'Skin color' goes to f_70011c6304 (scan object + 0x48 + 0xec), 'Iris color
  left' / 'Iris color right' to the same reader (+0xbc / +0xd4). f_70011c6304 takes exactly 3 floats, keeps them and
  a linearised copy (sRGB curve, threshold 0.04045, ((c + 0.055) / 1.055) ^ 2.4): the values are sRGB in 0..1. A wrong
  count sets every channel to 0.01 (near black), which matches the dark skin of the spike scan, which had no record.
- The editor's skin tones: CREATEPLAYERLAYERDEF.TXT names 12 base skin textures, SkinBase_T1A_1 .. SkinBase_T4C_1
  (4 tone groups, 3 variants each), in NSW/CREATEPLAYER/SKINR1.TEX: 1024 x 512 BC7 pictures in the head's own texture
  layout (UV_color). Their colours here are measured from those textures on the same skin patches the
  photo is measured on (the outer cheeks).
"""
import json
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

OPTIONS_FILE = Path(__file__).resolve().parent / 'data' / 'skin_options.json'
SKIN_BANK = 'NSW/CREATEPLAYER/SKINR1.TEX'
LAYER_DEF = 'NSW/CREATEPLAYER/CREATEPLAYERLAYERDEF.TXT'
TONES = [f'{g}{v}' for g in '1234' for v in 'ABC']
# Skin sample patches in the head's texture layout (u, v centre; u, v radius): the outer part of each cheek (MediaPipe
# points 116 / 123 / 147 and 345 / 352 / 376 on the base head, ~64 mm from the middle). Not the cheekbones beside the
# nose: in studio headshots the front light makes them read light for every face (Judge, Ohtani and Betts all measured
# L* 63-77 there, 46-68 on the outer cheeks, in the right order). Not the forehead: caps shade it, and the strip above
# the eyebrows was never taken from the photo (v1's paint.BROW_MARGIN_MM).
CHEEK_RIGHT = ((0.335, 0.44), (0.03, 0.045))     # the subject's right cheek (-x), seen on a picture's left
CHEEK_LEFT = ((0.665, 0.44), (0.03, 0.045))
REGIONS = (CHEEK_RIGHT, CHEEK_LEFT)
LIGHTNESS_WEIGHT = 2.0                           # L* counts double in the tone match (dark vs light matters most)
IRIS_RIGHT, IRIS_LEFT = 468, 473                 # MediaPipe iris centres (+ 4 edge points each)
# The same outer cheeks as polygons of MediaPipe face points, for measuring straight on the photo (v2): the subject's
# right cheek (seen on the picture's left), then its mirror on the left cheek.
CHEEK_POLYGONS = ((116, 117, 118, 50, 187, 147, 123), (345, 346, 347, 280, 411, 376, 352))
PHOTO_SKIN_TRIM = (0.20, 0.90)                   # keep luminance quantiles 20%..90%: no shadow / stubble, no shine

# Editor skin fields (evidence/editor/SKIN.md). SkinV picks the tone row: row = int(V / 255 * TONE_ROWS), blending into
# the next row past 0.75 of a row; slots 0..3 (TEXTURE_2..5, record +0x2E..+0x31) pick the A/B/C variant by the
# largest value. The palette sampled at (U, V) is made on the GPU at run time (CAP_SkinTonePalette, shader
# GenerateSkinPalette), not shipped, so U stays at the middle and V at the centre of the row.
SKIN_U, SKIN_V = 0x10, 0x11
VARIANT_SLOTS = (0x2E, 0x2F, 0x30, 0x31)
TONE_ROWS = 4                                    # CREATEPLAYERLAYERDEF.TXT SkinToneCount
SKIN_U_MIDDLE = 128
VARIANT_ON = 100
# The learned look model (tools\train_look.py, gitignored): skin U / V and eye colour as the game's own players carry
# them. The game's generic heads (the RTTS player's kind) sit darker in V than its sculpted heads at the same photo
# colour, so the model is asked for a generic head.
LOOK_MODEL = Path(__file__).resolve().parent / 'data' / 'look_model.npz'
GENERIC_HEAD = 1.0
BROWN_EYES = 4                                   # eye colours 0..3 are the browns, 4..13 the light ones
AUTO = object()                                  # look_model default: load_look_model()


@dataclass
class SkinOption:
    name: str
    index: int
    srgb: tuple = ()
    texture: str = ''


def in_patch(uv, patch):
    (cu, cv), (ru, rv) = patch
    uv = np.asarray(uv, float)
    return ((uv[..., 0] - cu) / ru) ** 2 + ((uv[..., 1] - cv) / rv) ** 2 <= 1.0


def skin_patches(uv):
    """True where a texture-layout position (u, v) is on a cheek or the forehead."""
    return np.logical_or.reduce([in_patch(uv, r) for r in REGIONS])


def to_linear(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def to_srgb(c):
    c = np.clip(np.asarray(c, float), 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def _lab(srgb):
    lin = to_linear(srgb)
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = lin @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


# ---- the game's skin tones ------------------------------------------------------------------------------------------

@lru_cache(maxsize=4)
def tone_texture(romfs, texture_name):
    """(512, 1024, 3) uint8: one of the game's base skin textures (head texture layout). Cached: treat as read-only."""
    from .tx12 import decode_bcn
    path = Path(romfs) / SKIN_BANK
    e = _bank(str(path)).find(texture_name)
    if e is None:
        raise KeyError(f'{texture_name} not in {path}')
    if e.raw[0x12c] != 22:
        raise ValueError(f'{texture_name}: texture format {e.raw[0x12c]}, expected 22 (BC7)')
    lv = e.levels[0]
    return decode_bcn(_bank(str(path)).level0_bytes(e), lv.w, lv.h, 7)[..., :3].copy()


@lru_cache(maxsize=1)
def _bank(path):
    from .tx12 import Bank
    return Bank(path)


def patch_median(img):
    """Median sRGB (0..1) of a texture-layout picture over the skin patches (texel centres). img: uint8 0..255 or
    float 0..1."""
    h, w = img.shape[:2]
    v, u = np.mgrid[:h, :w]
    uv = np.stack([(u + 0.5) / w, (v + 0.5) / h], -1)
    scale = 255.0 if np.issubdtype(np.asarray(img).dtype, np.integer) else 1.0
    return np.median(img[skin_patches(uv)].astype(float), 0) / scale


def base_names(romfs):
    """The SkinToneBaseName list of the layer definition file (the 12 base skin textures, in order)."""
    text = (Path(romfs) / LAYER_DEF).read_text(encoding='ascii', errors='replace')
    block = text.split('SkinToneBaseName', 1)[1].split('{', 1)[1].split('}', 1)[0]
    return [ln.strip() for ln in block.splitlines() if ln.strip()]


def measure_options(romfs):
    """[{index, name, texture, srgb}] measured from the install."""
    out = []
    for i, tex in enumerate(base_names(romfs)):
        tone = tex.split('_')[1][1:]                       # SkinBase_T1A_1 -> 1A
        srgb = patch_median(tone_texture(romfs, tex))
        out.append({'index': i, 'name': f'Tone {tone}', 'texture': tex, 'srgb': [round(float(x), 4) for x in srgb]})
    return out


@lru_cache(maxsize=1)
def options():
    data = json.loads(OPTIONS_FILE.read_text(encoding='utf-8'))
    return [SkinOption(o['name'], o['index'], tuple(o['srgb']), o.get('texture', '')) for o in data['options']]


def nearest_option(skin_srgb) -> SkinOption:
    """The game skin tone closest to skin_srgb: CIELAB distance with L* weighted LIGHTNESS_WEIGHT."""
    opts = options()
    diff = _lab(np.array([o.srgb for o in opts])) - _lab(np.asarray(skin_srgb, float))
    d = np.linalg.norm(diff * np.array([LIGHTNESS_WEIGHT, 1.0, 1.0]), axis=1)
    return opts[int(np.argmin(d))]


def fill_texture(skin_srgb, option, romfs):
    """(512, 1024, 3) float sRGB 0..1: the option's game skin texture (its detail: stubble, ears, lips), its colour
    moved per channel in linear light so that its skin patches' median equals skin_srgb."""
    detail = tone_texture(romfs, option.texture).astype(float) / 255.0
    ratio = to_linear(skin_srgb) / np.maximum(to_linear(patch_median(tone_texture(romfs, option.texture))), 1e-4)
    return to_srgb(to_linear(detail) * ratio)


# ---- photo -> editor values (v2) ------------------------------------------------------------------------------------

def _in_polygon(x, y, poly):
    """Even-odd test of points (x, y) against a polygon (K, 2)."""
    inside = np.zeros(np.shape(x), bool)
    for (x0, y0), (x1, y1) in zip(poly, np.roll(poly, -1, 0)):
        if y0 == y1:
            continue
        cross = ((y0 > y) != (y1 > y)) & (x < x0 + (y - y0) * (x1 - x0) / (y1 - y0))
        inside ^= cross
    return inside


def photo_skin(rgb, points):
    """(3,) sRGB 0..1: the median colour inside both cheek polygons (CHEEK_POLYGONS) of a photo (uint8 0..255, or
    float 0..1) with MediaPipe points in pixels, leaving out the darkest 20% and the brightest 10% by luminance."""
    rgb = np.asarray(rgb)
    points = np.asarray(points, float)
    h, w = rgb.shape[:2]
    px = []
    for poly in CHEEK_POLYGONS:
        xy = points[list(poly), :2]
        x0, y0 = np.maximum(np.floor(xy.min(0)).astype(int), 0)
        x1, y1 = np.minimum(np.ceil(xy.max(0)).astype(int) + 1, [w, h])
        if x0 >= x1 or y0 >= y1:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1] + 0.5
        px.append(rgb[y0:y1, x0:x1][_in_polygon(xx, yy, xy)].astype(float))
    px = np.concatenate(px) if px else np.zeros((0, 3))
    if not len(px):
        raise ValueError('photo_skin: no picture pixels inside the cheek polygons')
    lum = px @ np.array([0.2126, 0.7152, 0.0722])
    lo, hi = np.quantile(lum, PHOTO_SKIN_TRIM)
    keep = px[(lum >= lo) & (lum <= hi)]
    scale = 255.0 if np.issubdtype(rgb.dtype, np.integer) else 1.0
    return np.median(keep if len(keep) else px, 0) / scale


def skin_fields(skin_srgb, *, look_model=AUTO) -> dict:
    """{record offset: byte}: SkinU, SkinV and the four variant slots for a photo's cheek colour (photo_skin).
    With the learned look model (look_model: AUTO = load_look_model(), None = today's rule, or a LookModel) U and V
    are what the game's own players with that cheek colour carry, for a generic head (the RTTS player's). Without it
    (today's rule): U is the palette's middle and V the centre of the nearest game skin tone's row (nearest_option).
    Either way the variant's slot (A 0x2E, B 0x2F, C 0x30) is nearest_option's variant at 100, the other three 0."""
    tone = nearest_option(skin_srgb).name.split()[1]              # 'Tone 2B' -> '2B'
    row, variant = int(tone[0]) - 1, 'ABC'.index(tone[1])
    model = load_look_model() if look_model is AUTO else look_model
    if model is None:
        fields = {SKIN_U: SKIN_U_MIDDLE, SKIN_V: int(round((row + 0.5) / TONE_ROWS * 255))}
    else:
        u, v = model.skin_uv(skin_srgb)
        fields = {SKIN_U: _byte(u), SKIN_V: _byte(v)}
    for k, off in enumerate(VARIANT_SLOTS):
        fields[off] = VARIANT_ON if k == variant else 0
    return fields


def eye_colour_index(iris_srgb, tables, *, look_model=AUTO) -> int:
    """0..13: the game's eye colour for an iris colour (sRGB 0..1). With the learned look model (look_model as in
    skin_fields): brown (0..3) or light (4..13) by which side the model gives more weight, then the likeliest index on
    that side. Without it (today's rule), as f_700168e390 picks it: the nearest of the 14 reference colours by plain
    RGB distance, the first one on a tie. The editor has 16 eye colours (0..15, a 4-bit field); this rule and the
    learned model know only the 14 of the face-scan reference table. lookcolour.pick_eye chooses among all 16."""
    model = load_look_model() if look_model is AUTO else look_model
    if model is not None:
        return model.eye_index(iris_srgb)
    d = np.linalg.norm(np.asarray(tables.eye_colours, float) - np.asarray(iris_srgb, float), axis=1)
    return int(np.argmin(d))


# ---- the learned look model (tools\train_look.py) ------------------------------------------------------------------

def _byte(x) -> int:
    return int(np.clip(np.round(float(x)), 0, 255))


def look_design(lab, degree: int, generic=None) -> np.ndarray:
    """(N, K) model inputs from CIELAB colours (N, 3): the colours, their pairwise products when degree is 2, and the
    generic-head flag as a last column when given (a number or (N,)). tools\\train_look.py fits on the same columns."""
    lab = np.atleast_2d(np.asarray(lab, float))
    cols = [lab]
    if degree >= 2:
        cols.append(np.stack([lab[:, i] * lab[:, j] for i in range(3) for j in range(i, 3)], 1))
    if generic is not None:
        cols.append(np.broadcast_to(np.asarray(generic, float), (len(lab),))[:, None])
    return np.hstack(cols)


@dataclass(frozen=True)
class LookPart:
    """One fitted map: CIELAB colour, clamped to the training range (lo, hi), -> look_design -> standardised (mu, sd)
    -> [1, z] @ coef. coef is (1 + K,) for a value or (1 + K, 14) for the eye colour scores."""
    lo: np.ndarray
    hi: np.ndarray
    degree: int
    generic: bool
    mu: np.ndarray
    sd: np.ndarray
    coef: np.ndarray

    def __call__(self, srgb, generic=GENERIC_HEAD):
        lab = np.clip(_lab(np.clip(np.asarray(srgb, float), 0.0, 1.0)), self.lo, self.hi)
        x = look_design(lab, self.degree, generic if self.generic else None)
        return np.c_[np.ones(len(x)), (x - self.mu) / self.sd] @ self.coef


@dataclass(frozen=True)
class LookModel:
    """Skin U / V from the cheek colour and eye colour from the iris colour, learned from the game's own players
    (evidence\\v2-labels: the roster's appearance table against the players' MLB headshots)."""
    u: LookPart
    v: LookPart
    eye: LookPart

    def skin_uv(self, skin_srgb):
        return float(self.u(skin_srgb)[0]), float(self.v(skin_srgb)[0])

    def eye_scores(self, iris_srgb) -> np.ndarray:
        """(14,) probabilities of the 14 eye colours."""
        s = self.eye(iris_srgb)[0]
        p = np.exp(s - s.max())
        return p / p.sum()

    def eye_index(self, iris_srgb) -> int:
        p = self.eye_scores(iris_srgb)
        if p[:BROWN_EYES].sum() >= 0.5:
            return int(np.argmax(p[:BROWN_EYES]))
        return BROWN_EYES + int(np.argmax(p[BROWN_EYES:]))


LOOK_PARTS = ('u', 'v', 'eye')
_looks = {}
_warned = set()


def load_look_model(path=None):
    """The learned look model (default LOOK_MODEL; cached while the file is unchanged), or None when the file is
    missing: then skin_fields / eye_colour_index use today's rule, and one log line says so."""
    path = Path(LOOK_MODEL if path is None else path)
    try:
        st = path.stat()
    except FileNotFoundError:
        if str(path) not in _warned:
            _warned.add(str(path))
            print(f'face scan: no look model at {path} (make it with tools\\train_look.py); skin tone and eye colour '
                  'use the nearest game colour instead', file=sys.stderr)
        return None
    key = (str(path.resolve()), st.st_size, st.st_mtime_ns)
    if key not in _looks:
        with np.load(path) as z:
            parts = {p: LookPart(lo=z[f'{p}_lo'], hi=z[f'{p}_hi'], degree=int(z[f'{p}_degree']),
                                 generic=bool(z[f'{p}_generic']), mu=z[f'{p}_mu'], sd=z[f'{p}_sd'],
                                 coef=z[f'{p}_coef']) for p in LOOK_PARTS}
        _looks[key] = LookModel(**parts)
    return _looks[key]


# ---- CSV records ----------------------------------------------------------------------------------------------------

def iris_colour(photo, points, centre):
    """Median sRGB (0..1) inside one iris (centre point + its 4 edge points), leaving out the darkest 35% (pupil,
    lashes) and the brightest 10% (reflections). None if the iris is under 2 pixels across or off the picture."""
    c = points[centre, :2]
    r = np.linalg.norm(points[centre + 1:centre + 5, :2] - c, axis=1).mean() * 0.9
    h, w = photo.shape[:2]
    if not np.isfinite(r) or r < 1.0:
        return None
    x0, x1 = int(max(0, np.floor(c[0] - r))), int(min(w, np.ceil(c[0] + r) + 1))
    y0, y1 = int(max(0, np.floor(c[1] - r))), int(min(h, np.ceil(c[1] + r) + 1))
    if x0 >= x1 or y0 >= y1:
        return None
    yy, xx = np.mgrid[y0:y1, x0:x1] + 0.5
    px = photo[y0:y1, x0:x1][(xx - c[0]) ** 2 + (yy - c[1]) ** 2 <= r * r].astype(float)
    if len(px) < 4:
        return None
    lum = px @ np.array([0.2126, 0.7152, 0.0722])
    lo, hi = np.quantile(lum, [0.35, 0.9])
    keep = px[(lum >= lo) & (lum <= hi)]
    return np.median(keep if len(keep) else px, 0) / 255.0


def csv_records(painted, points) -> dict:
    """face_scan.csv records: 'Skin color' (sRGB 0..1, the photo's cheek / forehead median) and, when the picture and
    the face points are at hand, 'Iris color left' / 'Iris color right' (the subject's left / right eye)."""
    rec = {'Skin color': [float(x) for x in np.clip(painted.skin_srgb, 0.0, 1.0)]}
    photo = getattr(painted, 'photo', None)
    if points is not None and photo is not None:
        points = np.asarray(points, float)
        if points.shape[0] >= 478:
            for label, centre in (('Iris color left', IRIS_LEFT), ('Iris color right', IRIS_RIGHT)):
                col = iris_colour(photo, points, centre)
                if col is not None:
                    rec[label] = [float(x) for x in np.clip(col, 0.0, 1.0)]
    return rec
