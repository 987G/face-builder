"""Colours and complexion of a face picture as the game draws them (Face Scan v2, Task M1).

The editor's colour values (skin U/V, eye colour, brow / beard / hair colour U/V) are chosen by what they RENDER as:
tools\\make_catalogue_tables.py measured every catalogue shot of the editor (evidence\\catalogue: one neutral head,
one fixed camera per pass) with the same measures used on a photo here, and stored them in
facescan\\data\\catalogue_colours.npz (gitignored, game-derived). A photo's colour is not a render colour (studio
light, camera), so a small map photo CIELAB -> render CIELAB is fitted on the game's own players (their label values
give, through the catalogue, the render colour the game shows for them; their headshot gives the photo colour) and
stored in the same file. pick() measures the photo, maps each colour to the render colour it should look like, and
takes the editor value whose render is nearest (CIELAB delta E; U/V grids are interpolated).

Measures (photo and render alike, MediaPipe face points in pixels):
- skin: skin.photo_skin (outer cheek polygons, luminance-trimmed median);
- iris: the mean of skin.iris_colour of both eyes;
- brows: the darker half (by luminance) of both brow polygons (BROW_POLYGONS), median;
- beard: the chin / jaw polygon (BEARD_POLYGON) pixels at least BEARD_DARKER L* under the cheek skin, median, when at
  least BEARD_MIN_SHARE of the polygon is that dark;
- hair: the band above the forehead (HAIR_BAND) pixels that are not skin, median, unless a cap sits there (used
  only to move the brow-made hair colour's lightness, see HAIR_NUDGE_GAP);
- freckles: share of small dark spots on the cheeks and the nose bridge, at a fixed face size (freckle_share).
Task T5: when match passes the word model's readings (WordColours: probabilities of our labellers' colour words, from
hairwords), the hair and beard colours are the game colours of those words (words_uv over the anchors), not the
measures above.
Task T9: when match passes the eye word model (eyecolour.EyeWords: our labellers' eye-colour words read from the
irises), the eye colour is the game eye of its word, not pick_eye's.
"""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import skin

CATALOGUE = Path(__file__).resolve().parent / 'data' / 'catalogue_colours.npz'

# MediaPipe face mesh points. Brows: upper edge outer -> inner, then lower edge inner -> outer.
BROW_POLYGONS = ((70, 63, 105, 66, 107, 55, 65, 52, 53, 46), (300, 293, 334, 296, 336, 285, 295, 282, 283, 276))
PALE_BROW = (0.85, 0.95)         # brows this light against the cheeks (L* over L*) are lighter than the brow map can say
                                 # (1 in 20 of its labelled players reach 0.80, none 0.88): from the first on the map's
                                 # lightness moves to PALE_BROW_L, all the way at the second (look 8: Dustin May, 0.95)
PALE_BROW_L = 38.0               # render L* of the game's palest blond brows (catalogue table, U 62..124 at V 255)
PALE_BROW_A = 12.0               # ... and at least this red (a*): paler blonds than U 124's look green on pink skin
NEIGHBOUR_SHARE = 0.6            # a natural colour word lends its shades to the likeliest one, its neighbour in
                                 # lightness, from this share of its probability on: dirty blond hair splits between
                                 # brown and light brown, and the photo's own colour then says which shade
RED_GAP = 6.0                    # hair that is not red takes no shade this near (CIELAB) a red one: the warm browns
                                 # (U 160 and up) are named brown on a swatch but a whole head of them reads ginger
BROW_DARK_SHARE = 0.5            # keep the darker half of the brow polygon (the hairs, not the skin between them)
# Chin and jaw below the lower lip: lower lip outline left -> right, then the jaw line right -> left.
BEARD_POLYGON = (61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291,
                 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172)
BEARD_DARKER = 10.0              # L* under the cheek skin for a pixel to count as beard
BEARD_MIN_SHARE = 0.2            # share of the chin polygon that must be beard-dark for a beard colour
FOREHEAD_TOP = (10, 109, 67, 103, 338, 297, 332)
EYE_OUTER = (33, 263)
HAIR_BAND = (0.15, 0.55)         # band above the forehead top, in eye-corner distances
HAIR_NOT_SKIN = 15.0             # CIELAB delta E from the cheek skin for a pixel to count as hair
HAIR_MIN_SHARE = 0.25
# Hair colour always comes from the brows through maps['hair'] (fitted on brow colours: every labelled headshot wears a
# cap, so no map from visible hair exists). Visible hair only moves its lightness, and only when it clearly disagrees
# with the brows (blond hair over dark brows, say): photo hair L* more than HAIR_NUDGE_GAP from the brows' L*. Then the
# target's L* moves by the gap times the map's own L* slope at the brow colour (hair_lightness_slope).
HAIR_NUDGE_GAP = 20.0
# Freckles (freckle_share; Task T1: of the fixed-size variants scored with the conservative bar FRECKLE_MIN, the best
# F1 on Task M2's tuning players, evidence\v2-tune1\freckles.py and freckle_bar.py): the face at FRECKLE_D px between
# the eyes' outer corners; a spot is FRECKLE_DARK (relative) darker than its surroundings (a FRECKLE_LARGE px blur)
# after a FRECKLE_SMALL px blur takes off the noise.
FRECKLE_D = 128.0
FRECKLE_SMALL = 0.7
FRECKLE_LARGE = 1.5
FRECKLE_DARK = 0.03
FRECKLE_NOSE = (168, 193, 417, 122, 351, 196, 419, 3, 248, 51, 281, 5, 195, 197, 6)   # the nose bridge (hull)
FRECKLE_MEASURE = 2              # version of freckle_share (1: Task M1's eye-distance-scaled cheeks), kept with caches

# Record offsets / bits (appearance.py, evidence\\editor\\EDITOR.md, catalogue RESULT.md spot check).
SKIN_U, SKIN_V = 0x10, 0x11
BROW_U, BROW_V, BEARD_U, BEARD_V, HAIR_U, HAIR_V = 0x1D, 0x1E, 0x1F, 0x20, 0x21, 0x22
COMPLEXION_SLOTS = (0x2E, 0x2F, 0x30, 0x31)      # "Skin Complexion" Type A..D amounts (slots 0..3)
FRECKLE_AMOUNT = 0x2E + 23                       # slot 23 SKIN_FRECKLES
EYE_BITS = (1, 4)                                # 0..15 = "Eye Color 1".."Eye Color 16"
FRECKLE_BITS = (46, 3)                           # 0 none, 1..3 = "Freckles 1".."Freckles 3"
N_EYES = 16


def _lab(srgb):
    return skin._lab(np.clip(np.asarray(srgb, float), 0.0, 1.0))


def _polygon_pixels(rgb, points, poly):
    """(K, 3) float pixels of rgb inside the polygon of the given face points."""
    h, w = rgb.shape[:2]
    xy = np.asarray(points, float)[list(poly), :2]
    x0, y0 = np.maximum(np.floor(xy.min(0)).astype(int), 0)
    x1, y1 = np.minimum(np.ceil(xy.max(0)).astype(int) + 1, [w, h])
    if x0 >= x1 or y0 >= y1:
        return np.zeros((0, 3))
    yy, xx = np.mgrid[y0:y1, x0:x1] + 0.5
    return rgb[y0:y1, x0:x1][skin._in_polygon(xx, yy, xy)].astype(float)


def _scale(rgb):
    return 255.0 if np.issubdtype(np.asarray(rgb).dtype, np.integer) else 1.0


def iris_colour(rgb, points):
    """(3,) sRGB 0..1: mean of both irises (skin.iris_colour), or None when neither can be read."""
    rgb = np.asarray(rgb)
    if _scale(rgb) == 1.0:
        rgb = np.round(np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    seen = [c for c in (skin.iris_colour(rgb, points, skin.IRIS_LEFT), skin.iris_colour(rgb, points, skin.IRIS_RIGHT))
            if c is not None]
    return np.mean(seen, 0) if seen else None


def brow_colour(rgb, points):
    """(3,) sRGB 0..1: median of the darker half of both brow polygons, or None."""
    rgb = np.asarray(rgb)
    px = np.concatenate([_polygon_pixels(rgb, points, p) for p in BROW_POLYGONS])
    if len(px) < 8:
        return None
    lum = px @ np.array([0.2126, 0.7152, 0.0722])
    keep = px[lum <= np.quantile(lum, BROW_DARK_SHARE)]
    return np.median(keep, 0) / _scale(rgb)


def beard_colour(rgb, points, skin_srgb=None):
    """(3,) sRGB 0..1 of the beard on chin and jaw, or None when too little of it is darker than the skin."""
    rgb = np.asarray(rgb)
    px = _polygon_pixels(rgb, points, BEARD_POLYGON)
    if len(px) < 16:
        return None
    sk = skin.photo_skin(rgb, points) if skin_srgb is None else np.asarray(skin_srgb, float)
    lab = _lab(px / _scale(rgb))
    dark = lab[:, 0] < _lab(sk)[0] - BEARD_DARKER
    if dark.mean() < BEARD_MIN_SHARE:
        return None
    return np.median(px[dark], 0) / _scale(rgb)


def hair_colour(rgb, points, skin_srgb=None, capped=False):
    """(3,) sRGB 0..1 of the hair seen above the forehead, or None (capped, or too little non-skin there)."""
    if capped:
        return None
    rgb = np.asarray(rgb)
    points = np.asarray(points, float)
    h, w = rgb.shape[:2]
    d = float(np.linalg.norm(points[EYE_OUTER[0], :2] - points[EYE_OUTER[1], :2]))
    top = float(points[list(FOREHEAD_TOP), 1].min())
    x0, x1 = sorted(points[list(EYE_OUTER), 0])
    ya, yb = int(max(0, np.floor(top - HAIR_BAND[1] * d))), int(min(h, np.ceil(top - HAIR_BAND[0] * d)))
    xa, xb = int(max(0, np.floor(x0))), int(min(w, np.ceil(x1)))
    if xb - xa < 4 or yb - ya < 4:
        return None
    px = rgb[ya:yb, xa:xb].reshape(-1, 3).astype(float)
    sk = skin.photo_skin(rgb, points) if skin_srgb is None else np.asarray(skin_srgb, float)
    lab, sk_lab = _lab(px / _scale(rgb)), _lab(sk)
    hair = np.linalg.norm(lab - sk_lab, axis=1) > HAIR_NOT_SKIN      # not "darker": blond hair can be lighter
    if hair.mean() < HAIR_MIN_SHARE:
        return None
    return np.median(px[hair], 0) / _scale(rgb)


def freckle_share(rgb, points):
    """0..1: share of the cheeks and the nose bridge in small dark spots, measured at a fixed face size: the picture is
    laid upright with the eyes' outer corners FRECKLE_D px apart (area resampling), then a spot is where the L*
    blurred by FRECKLE_LARGE px lies more than FRECKLE_DARK (relative) above the L* blurred by FRECKLE_SMALL px. The
    fixed size keeps the score alike across photos of one face (Task T1: Judge 0.031 / 0.033 on his two photos; the
    old eye-distance-scaled measure gave 0.055 / 0.072)."""
    import cv2
    rgb = np.asarray(rgb)
    if _scale(rgb) == 1.0:
        rgb = np.round(np.clip(rgb, 0, 1) * 255)
    points = np.asarray(points, float)
    a, b = points[EYE_OUTER[0], :2], points[EYE_OUTER[1], :2]
    v = b - a
    k = FRECKLE_D / max(float(np.hypot(*v)), 1e-6)
    ang = -np.arctan2(v[1], v[0])
    r = k * np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    size = int(3 * FRECKLE_D)
    m = np.hstack([r, (np.array([size / 2, 1.2 * FRECKLE_D]) - r @ ((a + b) / 2))[:, None]])
    img = cv2.warpAffine(np.ascontiguousarray(rgb, np.uint8), m, (size, size), flags=cv2.INTER_AREA,
                         borderMode=cv2.BORDER_REPLICATE)
    q = points[:, :2] @ m[:, :2].T + m[:, 2]
    region = np.zeros((size, size), np.uint8)
    for poly in skin.CHEEK_POLYGONS:
        cv2.fillPoly(region, [np.round(q[list(poly)] * 4).astype(np.int32)], 1, shift=2)
    cv2.fillPoly(region, [cv2.convexHull(np.round(q[list(FRECKLE_NOSE)] * 4).astype(np.int32))], 1, shift=2)
    inside = region.astype(bool)
    if not inside.any():
        return 0.0
    L = _lab(img.astype(float) / 255.0)[..., 0]
    fine, wide = cv2.GaussianBlur(L, (0, 0), FRECKLE_SMALL), cv2.GaussianBlur(L, (0, 0), FRECKLE_LARGE)
    spots = (wide - fine) / np.maximum(wide, 1.0) > FRECKLE_DARK
    return float(spots[inside].mean())


# ---- catalogue tables and the photo -> render maps -----------------------------------------------------------------

UV_GRIDS = ('skin', 'hair', 'brow', 'beard')
MAP_NAMES = ('skin', 'eye', 'brow', 'hair', 'beard')
NATURAL_V0 = 16                  # hair / brow / beard palette rows 0..15 are dyed hue bands (styles.py natural_v0)
MAX_SPREAD = 1.6                 # largest stretch ColourMap.fit(keep_spread=True) applies
GENERIC_HEAD = 0.25              # share of the generic heads' darker skin labels used (1 until look 9). Only 95 of them
                                 # carry labels; the 1,178 players with a modelled head, whose neck has to meet a scanned
                                 # face, are the better guide: a quarter brings the rendered L* of our tone nearest theirs
                                 # (3.7 off; all of it 4.7, none 3.8), and light faces no longer come out tanned
DARK_LIFT = (4.5, 30.0, 36.0)    # the map runs this many L* too dark on the darkest photos (the same players): all of it
                                 # up to the first cheek L*, none from the second ...
DARK_WARMTH = (0.45, 0.5)        # ... with this much a* and b* for each L*, as the palette warms: L* alone went greenish
GENERIC_FADE = (40.0, 60.0)      # photo cheek L*: the generic heads' darker skin labels (6 L* under the sculpted heads')
                                 # count fully from the second on and not at all under the first. Nearly every generic
                                 # head the map was fitted on is light: the 3 dark ones are labelled as light as the
                                 # sculpted ones, and the full offset made dark skin 9 L* too dark and greyish (look 8)


def _interp(uv, lab, q, fill=True) -> np.ndarray:
    from scipy.interpolate import griddata
    out = griddata(uv, lab, q, method='linear')
    bad = ~np.isfinite(out).all(1)
    if fill and bad.any():
        out[bad] = griddata(uv, lab, q[bad], method='nearest')
    return out


def _dense(uv, lab, natural_v0=None) -> np.ndarray:
    """(256, 256, 3) CIELAB at every (U, V) (indexed [v, u]): linear interpolation of the measured points, nearest
    outside their hull. natural_v0 (hair-ish palettes): the rows from natural_v0 on come from the measured natural
    rows alone, and the rows above the first fully interpolated natural row repeat it, so they never blend with the
    dyed hue rows (the hair pass measures V 0, then V 31: a blend made the near-black rows 16..30, the roster's
    commonest hair, render like a bright dye in the table; the game's palette is flat there)."""
    uv, lab = np.asarray(uv, float), np.asarray(lab, float)
    vv, uu = np.mgrid[0:256, 0:256]
    q = np.stack([uu.ravel(), vv.ravel()], 1).astype(float)
    out = _interp(uv, lab, q).reshape(256, 256, 3)
    nat = uv[:, 1] >= natural_v0 if natural_v0 is not None else None
    if nat is not None and nat.sum() >= 3:
        lin = _interp(uv[nat], lab[nat], q, fill=False).reshape(256, 256, 3)
        full = _interp(uv[nat], lab[nat], q).reshape(256, 256, 3)
        whole = [v for v in range(natural_v0, 256) if np.isfinite(lin[v]).all()]
        out[natural_v0:] = full[natural_v0:]
        if whole:
            out[natural_v0:whole[0]] = full[whole[0]]
    return out


@dataclass(frozen=True)
class ColourMap:
    """Photo CIELAB -> render CIELAB: inputs clamped to the training range (lo, hi), skin.look_design (linear or with
    pairwise products, + the generic-head flag when `generic`), standardised (mu, sd), [1, z] @ coef (1 + K, 3), then
    stretched about `centre` by `spread` (3,) per channel.

    The stretch keeps the players' spread: a least-squares fit on a noisy photo measure pulls every prediction toward
    the average (regression dilution: light faces come out darker, dark faces lighter, which is what the game showed
    for Judge and Betts). With keep_spread the training predictions are stretched to the training targets' standard
    deviation (factor 1..MAX_SPREAD per channel; max_spread=inf for the hair-ish maps, whose brow measure predicts
    so weakly that a capped stretch still pulled dark hair to a mid brown, Task T1)."""
    lo: np.ndarray
    hi: np.ndarray
    degree: int
    generic: bool
    mu: np.ndarray
    sd: np.ndarray
    coef: np.ndarray
    centre: np.ndarray = field(default_factory=lambda: np.zeros(3))
    spread: np.ndarray = field(default_factory=lambda: np.ones(3))

    @classmethod
    def fit(cls, x_lab, y_lab, generic, degree: int, alpha: float, keep_spread: bool = False,
            max_spread: float = None, weights=None) -> 'ColourMap':
        """weights: per-row weights of the least squares (None: all 1; Task T3's hair map balances the hair
        categories)."""
        x_lab, y_lab = np.asarray(x_lab, float), np.asarray(y_lab, float)
        lo, hi = x_lab.min(0), x_lab.max(0)
        x = skin.look_design(x_lab, degree, generic)
        mu, sd = x.mean(0), x.std(0)
        sd = np.where(sd > 1e-9, sd, 1.0)
        a = np.c_[np.ones(len(x)), (x - mu) / sd]
        reg = alpha * np.eye(a.shape[1])
        reg[0, 0] = 0.0
        w = np.ones(len(a)) if weights is None else np.asarray(weights, float) * len(a) / np.sum(weights)
        coef = np.linalg.solve(a.T @ (a * w[:, None]) + reg, a.T @ (y_lab * w[:, None]))
        m = cls(lo, hi, degree, generic is not None, mu, sd, coef)
        if not keep_spread:
            return m
        pred = a @ coef
        spread = np.clip(y_lab.std(0) / np.maximum(pred.std(0), 1e-9), 1.0,
                         MAX_SPREAD if max_spread is None else max_spread)
        return cls(lo, hi, degree, generic is not None, mu, sd, coef, pred.mean(0), spread)

    def __call__(self, lab, generic=GENERIC_HEAD) -> np.ndarray:
        lab = np.clip(np.atleast_2d(np.asarray(lab, float)), self.lo, self.hi)
        x = skin.look_design(lab, self.degree, generic if self.generic else None)
        y = np.c_[np.ones(len(x)), (x - self.mu) / self.sd] @ self.coef
        return self.centre + (y - self.centre) * self.spread

    def describe(self) -> str:
        return (f'degree {self.degree}, generic flag {self.generic}, {self.coef.shape[0] - 1} inputs, spread '
                f'{np.round(self.spread, 2).tolist()}')

    def to_arrays(self, name: str) -> dict:
        return {f'map_{name}_{k}': np.asarray(getattr(self, k)) for k in ('lo', 'hi', 'degree', 'generic', 'mu', 'sd',
                                                                           'coef', 'centre', 'spread')}

    @classmethod
    def from_arrays(cls, z, name: str) -> 'ColourMap':
        g = lambda k: z[f'map_{name}_{k}']   # noqa: E731
        return cls(g('lo'), g('hi'), int(g('degree')), bool(g('generic')), g('mu'), g('sd'), g('coef'), g('centre'),
                   g('spread'))


@dataclass
class Catalogue:
    """What the editor's colour options render as (CIELAB), from tools\\make_catalogue_tables.py."""
    dense: dict                      # name -> (256, 256, 3) [v, u] for UV_GRIDS
    eye_lab: np.ndarray              # (16, 3)
    type_shift: np.ndarray           # (4, 3) cheek shift of Skin Complexion Type A..D at amount 100
    freckle_share: np.ndarray        # (3, 3) Freckles 1..3 at amounts 0 / 50 / 100
    maps: dict = field(default_factory=dict)   # 'skin', 'eye', 'brow', 'hair', 'beard' -> ColourMap

    @classmethod
    def from_arrays(cls, z) -> 'Catalogue':
        dense = {k: _dense(np.asarray(z[f'{k}_uv'], float), np.asarray(z[f'{k}_lab'], float),
                           None if k == 'skin' else NATURAL_V0) for k in UV_GRIDS}
        maps = {k: ColourMap.from_arrays(z, k) for k in MAP_NAMES
                if f'map_{k}_coef' in getattr(z, 'files', z)}
        return cls(dense, np.asarray(z['eye_lab'], float), np.asarray(z['type_shift'], float),
                   np.asarray(z['freckle_share'], float), maps)

    def lab(self, name: str, u, v) -> np.ndarray:
        """CIELAB of a U/V grid at (u, v) (rounded to whole values, clipped to 0..255)."""
        ui, vi = (int(np.clip(round(float(t)), 0, 255)) for t in (u, v))
        return self.dense[name][vi, ui]

    def skin_lab(self, u, v):
        return self.lab('skin', u, v)

    def brow_lab(self, u, v):
        return self.lab('brow', u, v)

    def nearest_uv(self, name: str, target_lab, v_min: int = 0) -> tuple:
        """(u, v): the grid value whose render is nearest target_lab (CIELAB delta E), V >= v_min."""
        d = np.linalg.norm(self.dense[name][v_min:] - np.asarray(target_lab, float), axis=-1)
        v, u = np.unravel_index(int(np.argmin(d)), d.shape)
        return int(u), int(v) + v_min

    def nearest_eye(self, target_lab) -> int:
        return int(np.argmin(np.linalg.norm(self.eye_lab - np.asarray(target_lab, float), axis=1)))


_catalogues = {}


def load_catalogue(path=None):
    """The catalogue tables + maps (default CATALOGUE; cached while the file is unchanged), or None when missing."""
    path = Path(CATALOGUE if path is None else path)
    try:
        st = path.stat()
    except FileNotFoundError:
        return None
    key = (str(path.resolve()), st.st_size, st.st_mtime_ns)
    if key not in _catalogues:
        with np.load(path) as z:
            _catalogues[key] = Catalogue.from_arrays({k: z[k] for k in z.files})
    return _catalogues[key]


# ---- photo -> editor values -----------------------------------------------------------------------------------------

# Skin Complexion type written: Type B (slot 1) at 100, as 57 of the 95 generic-head players in the roster carry it
# (A 17, C 10, D 7; always at 100). No photo measure predicted the type better than that; the type's own small shift of
# the cheek colour (Catalogue.type_shift) is taken off before the skin tone is looked up.
COMPLEXION_TYPE = 1
COMPLEXION_AMOUNT = 100
# Freckles only on light skin (photo cheek L* over FRECKLE_MIN_L) with a clear spot share; then "Freckles 1" (the
# pattern every freckled roster player but three carries) at FRECKLE_ON_AMOUNT (where the catalogue shows them).
# The photo measure is weak (separates the roster's freckled players at AUC ~0.6), so the bar is high on purpose:
# FRECKLE_MIN = the 90th percentile of the unfreckled light-skinned tuning players (Task M2's split, Task T1).
FRECKLE_MIN_L = 55.0
FRECKLE_MIN = 0.021
FRECKLE_PATTERN = 1
FRECKLE_ON_AMOUNT = 50
DEFAULT_EYE = 3                  # most common roster eye colour, when no iris can be read
DEFAULT_HAIR_UV = (78, 19)       # dark brown, when no brow can be read
N_SKIN_LAYERS = 34               # m_appearanceValues slots 0..33: complexion, marks, wrinkles, freckles
PIMPLES, MOLES = 0x27, 0x28
AUTO = object()


class NoCatalogue(FileNotFoundError):
    pass


# ---- colour words (Task T5) -----------------------------------------------------------------------------------------
# Our labellers named hair and beard colours in words (evidence\v2-vlabels3); hairwords' classifiers give a photo's
# probabilities of those words, and each word has a game colour, its anchor (tools\train_capcolour.py anchors: the
# medoid of the roster's own colours whose catalogue render has that word). A render's word: grey (chroma under
# WORD_GREY_C, from L* 14; white from WORD_WHITE_L; no white beard word) and red (chroma WORD_RED_C or more, hue at most
# WORD_RED_HUE degrees, L* WORD_RED_L or more) set by eye on the catalogue sheets; the natural browns by lightness cuts
# (stored with the model: the roster's L* quantiles at the labels' cumulative shares).
COLOUR_WORDS = {'hair': ('black', 'dark_brown', 'brown', 'light_brown', 'blond', 'red', 'gray', 'white'),
                'beard': ('black', 'dark_brown', 'brown', 'light_brown', 'blond', 'red', 'mixed_gray', 'gray')}
NATURAL_WORDS = ('black', 'dark_brown', 'brown', 'light_brown', 'blond')     # darkest first
MERGED_WORDS = {'black': 'dark', 'dark_brown': 'dark', 'brown': 'browns', 'light_brown': 'browns'}
WORD_GREY_C, WORD_GREY_L, WORD_WHITE_L = 7.0, 14.0, 40.0
WORD_RED_C, WORD_RED_HUE, WORD_RED_L = 19.0, 60.0, 15.0


def colour_word(lab, grid: str, cuts) -> np.ndarray:
    """The word (object array, or a str for one colour) of render CIELAB colours (..., 3) of a grid ('hair' / 'beard')
    (see the notes above)."""
    lab = np.asarray(lab, float)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    C, h = np.hypot(a, b), np.degrees(np.arctan2(b, a))
    band = np.searchsorted(np.asarray(cuts, float), L, side='right')
    out = np.asarray(np.array(NATURAL_WORDS, dtype=object)[band], dtype=object)
    out[(C >= WORD_RED_C) & (h <= WORD_RED_HUE) & (L >= WORD_RED_L)] = 'red'
    out[(C < WORD_GREY_C) & (L >= WORD_GREY_L)] = 'gray'
    out[(C < WORD_GREY_C) & (L >= WORD_WHITE_L)] = 'white' if grid == 'hair' else 'gray'
    return out if out.ndim else str(out[()])


def merged_word(word: str) -> str:
    """black / dark_brown -> dark, brown / light_brown -> browns (the labellers' commonest mix-ups); others as they are."""
    return MERGED_WORDS.get(word, word)


def parse_decide(decide: str) -> tuple:
    """(rule, {word: threshold}) of a decision: 'argmax' / 'expected' / 'expected_lab', then ';word=threshold' leans
    (Task T6, argmax only: grey and blond hair the likeliest word would lose)."""
    rule, *rest = str(decide).split(';')
    return rule, {w: float(t) for w, t in (x.split('=') for x in rest)}


LEAN_FIRST = ('blond',)            # T6 fix round 1: a blond lean wins over a grey one (young blond men read grey)


def leaned_word(proba: dict, lean: dict) -> str:
    """The first lean word (LEAN_FIRST first, then as listed) whose probability reaches its threshold, else the
    likeliest word."""
    order = [w for w in LEAN_FIRST if w in lean] + [w for w in lean if w not in LEAN_FIRST]
    return next((w for w in order if proba.get(w, 0.0) >= lean[w]), max(proba, key=proba.get))


class WordProbs(dict):
    """Colour word -> probability (a dict), with what the shade within the word needs (T6, look check 5): target, this
    photo's own hair / beard colour mapped photo -> render (CIELAB), and renders, {word: ((U, V), ...)} the captured
    renders that 2 of 3 labellers named with each word (hairwords.HairWords.renders)."""

    def __init__(self, proba, target=None, renders=None):
        super().__init__(proba)
        self.target = None if target is None else np.asarray(target, float)
        self.renders = renders or {}


HUE_WEIGHT = 2.0                  # T8 fix round 1: hue error counts this many times in the shade's distance


def shade_distance(lab, target, hue_weight: float = HUE_WEIGHT) -> float:
    """The shade's distance between two CIELAB colours: lightness, chroma and hue differences (CIE dH), the hue one
    times hue_weight (1: plain Lab distance), so a render of another hue loses (an orange one for an ash photo)."""
    lab, target = np.asarray(lab, float), np.asarray(target, float)
    c1, c2 = np.hypot(lab[1], lab[2]), np.hypot(target[1], target[2])
    dh2 = max(float(np.sum((lab[1:] - target[1:]) ** 2) - (c1 - c2) ** 2), 0.0)
    return float(np.sqrt((lab[0] - target[0]) ** 2 + (c1 - c2) ** 2 + hue_weight ** 2 * dh2))


def shade_uv(proba, uv, decide: str, cat: 'Catalogue', grid: str, hue_weight: float = HUE_WEIGHT) -> tuple:
    """(U, V) written for the decided word: with an argmax decision and a WordProbs carrying a target, the decided
    word's by-eye render nearest the target (shade_distance: hue weighed); otherwise `uv` (the anchor) as it is."""
    rule, lean = parse_decide(decide)
    target, renders = getattr(proba, 'target', None), getattr(proba, 'renders', {})
    if rule != 'argmax' or target is None:
        return tuple(int(x) for x in uv)
    cand = renders.get(leaned_word(proba, lean))
    if not cand:
        return tuple(int(x) for x in uv)
    word = leaned_word(proba, lean)
    if grid == 'hair' and word in NATURAL_WORDS:
        i = NATURAL_WORDS.index(word)
        for w in NATURAL_WORDS[max(i - 1, 0):i] + NATURAL_WORDS[i + 1:i + 2]:
            if proba.get(w, 0.0) >= NEIGHBOUR_SHARE * proba.get(word, 0.0) > 0:
                cand = (*cand, *renders.get(w, ()))
    if grid == 'hair' and word != 'red' and renders.get('red'):
        red = np.array([cat.lab(grid, u, v) for u, v in renders['red']])
        clear = [c for c in cand if np.linalg.norm(red - cat.lab(grid, *c), axis=1).min() >= RED_GAP]
        cand = clear or cand
    d = [shade_distance(cat.lab(grid, u, v), target, hue_weight) for u, v in cand]
    return tuple(int(x) for x in cand[int(np.argmin(d))])


def words_uv(proba: dict, anchors: dict, cat: 'Catalogue', grid: str, decide: str) -> tuple:
    """(U, V) of word probabilities: 'argmax' = the likeliest word's anchor; 'expected' = the natural value (V >=
    NATURAL_V0) whose render is nearest on average to the words' anchors' renders, weighted by their probabilities;
    'expected_lab' (Task T6) = the natural value whose render is nearest the probability-weighted mean of the anchors'
    renders (CIELAB)."""
    missing = [w for w in proba if w not in anchors]
    if missing:
        raise ValueError(f'no {grid} colour for the words {missing}')
    decide, lean = parse_decide(decide)
    if decide == 'argmax':
        return tuple(int(x) for x in anchors[leaned_word(proba, lean)])
    if decide not in ('expected', 'expected_lab') or lean:
        raise ValueError(f"decide must be 'argmax' (with leans), 'expected' or 'expected_lab', got {decide!r}")
    words = [w for w, p in proba.items() if p > 0]
    pal = cat.dense[grid][NATURAL_V0:]
    target = np.array([cat.lab(grid, *anchors[w]) for w in words])
    if decide == 'expected_lab':
        mean = sum(proba[w] * t for w, t in zip(words, target)) / sum(proba[w] for w in words)
        cost = np.linalg.norm(pal - mean, axis=-1)
    else:
        cost = np.zeros(pal.shape[:2])
        for w, t in zip(words, target):
            cost += proba[w] * np.linalg.norm(pal - t, axis=-1)
    v, u = np.unravel_index(int(np.argmin(cost)), cost.shape)
    return int(u), int(v) + NATURAL_V0


def _rank(word: str, lightest: bool) -> float:
    """Lightness rank of a natural word (NATURAL_WORDS index), a merged one's lightest (hair) or darkest (beard) member;
    None for red and greys."""
    members = [w for w, m in MERGED_WORDS.items() if m == word] or [word]
    ranks = [NATURAL_WORDS.index(w) for w in members if w in NATURAL_WORDS]
    return (max(ranks) if lightest else min(ranks)) if ranks else None


def limit_beard(proba: dict, hair_word: str, margin: int, clear: float) -> dict:
    """Beard word probabilities with the natural words more than `margin` steps lighter than the hair's word dropped
    (and the rest renormalised), unless the likeliest beard word reaches `clear` (the photo says so clearly). Red and
    grey beards, and beards under red or grey hair, are kept; all dropped: the lightest word allowed."""
    h = _rank(hair_word, lightest=True)
    if h is None or max(proba.values()) >= clear:
        return dict(proba)
    keep = {w: p for w, p in proba.items() if _rank(w, lightest=False) is None or _rank(w, False) <= h + margin}
    if len(keep) == len(proba):
        return dict(proba)
    total = sum(keep.values())
    if total <= 0:
        return {NATURAL_WORDS[min(int(h + margin), len(NATURAL_WORDS) - 1)]: 1.0}
    return {w: p / total for w, p in keep.items()}


def _decided(proba: dict, decide: str, uv, cat: 'Catalogue', grid: str, cuts) -> str:
    """'<word> <U>/<V> (p=...)': the colour written, its word (the likeliest word for 'argmax', the written render's
    word for 'expected') and that word's probability (of its merged word when only that was read), look check 4."""
    rule, lean = parse_decide(decide)
    word = leaned_word(proba, lean) if rule == 'argmax' else str(colour_word(cat.lab(grid, *uv), grid, cuts[grid]))
    p = proba.get(word, proba.get(merged_word(word)))
    return f'{word} {uv[0]}/{uv[1]}' + ('' if p is None else f' (p={p:.2f})')


@dataclass(frozen=True)
class WordColours:
    """hairwords' colour readings for pick: word probabilities of the hair (None: no hair colour read, the brows
    decide) and of the beard (None: the beard measure, as before), and the model's anchors, cuts and rules."""
    hair: dict
    hair_note: str
    beard: dict
    beard_note: str
    anchors: dict                # 'hair' / 'beard' -> {word: (U, V)}
    cuts: dict                   # 'hair' / 'beard' -> lightness cuts (colour_word)
    decide: dict                 # 'hair' / 'beard' -> words_uv's decision (parse_decide)
    beard_margin: int            # limit_beard
    beard_clear: float


@dataclass(frozen=True)
class LookColours:
    """Every colour and complexion value pick() chooses (editor values; each field explicit)."""
    skin_u: int
    skin_v: int
    complexion: tuple            # Skin Complexion Type A..D amounts (slots 0..3, record 0x2E..0x31), 0..100
    eye: int                     # 0..15 ("Eye Color 1".."16")
    brow_u: int
    brow_v: int
    beard_u: int
    beard_v: int
    hair_u: int
    hair_v: int
    freckles: int                # freckle pattern 0 none, 1..3 (word-0 bits 46..48)
    freckle_amount: int          # slot 23, 0..100
    sources: dict = field(default_factory=dict, compare=False)   # what each colour was read from (for notes)

    def bytes_(self) -> dict:
        """{record offset: byte}: skin U/V, brow / beard / hair colour U/V, pimples and moles 0, and all 34 skin
        layer slots (complexion type, freckle amount, every other layer 0)."""
        out = {SKIN_U: self.skin_u, SKIN_V: self.skin_v, BROW_U: self.brow_u, BROW_V: self.brow_v,
               BEARD_U: self.beard_u, BEARD_V: self.beard_v, HAIR_U: self.hair_u, HAIR_V: self.hair_v,
               PIMPLES: 0, MOLES: 0}
        for k in range(N_SKIN_LAYERS):
            out[0x2E + k] = 0
        out.update(complexion_bytes(self.complexion))
        out[FRECKLE_AMOUNT] = self.freckle_amount
        return out

    def bits(self) -> list:
        """[(first bit, width, value)]: eye colour and freckle pattern."""
        return [(*EYE_BITS, self.eye), (*FRECKLE_BITS, self.freckles)]


def complexion_bytes(complexion) -> dict:
    """{offset: byte}: the Skin Complexion slots 0..3 (Type A..D amounts) and +0xF0, the type (evidence\\v2-look5\\
    COMPLEXION.md): the index of the one non-zero slot, 255 (Normal) when all are 0. The editor allows one type: with
    several non-zero amounts the largest is kept (the first of equals) and the others are zeroed."""
    from .appearance import CURRENT_SKIN_EFFECT
    amounts = [int(a) for a in complexion]
    k = max(range(4), key=lambda i: (amounts[i], -i))
    out = {off: (amounts[i] if i == k else 0) for i, off in enumerate(COMPLEXION_SLOTS)}
    out[CURRENT_SKIN_EFFECT] = k if amounts[k] > 0 else 255
    return out


def generic_share(cheek_l: float) -> float:
    """How much of the skin map's generic-head offset counts for a photo's cheek L* (GENERIC_FADE)."""
    return GENERIC_HEAD * float(np.clip((cheek_l - GENERIC_FADE[0]) / (GENERIC_FADE[1] - GENERIC_FADE[0]), 0, 1))


def dark_lift(cheek_l: float) -> float:
    """L* added to the skin map's answer for a photo's cheek L* (DARK_LIFT)."""
    lift, full, none = DARK_LIFT
    return lift * float(np.clip((none - cheek_l) / (none - full), 0, 1))


def pale_brow(render, light: float) -> tuple:
    """(render CIELAB, share): the brow map's answer moved toward PALE_BROW_L for brows `light` x as light as the
    cheeks (PALE_BROW); share 0 leaves it as it is."""
    share = float(np.clip((light - PALE_BROW[0]) / (PALE_BROW[1] - PALE_BROW[0]), 0, 1))
    out = np.array(render, float)
    out[0] += share * max(PALE_BROW_L - out[0], 0.0)
    out[1] += share * max(PALE_BROW_A - out[1], 0.0)
    return out, share


def hair_lightness_slope(cmap: ColourMap, brow_lab, step: float = 2.0) -> float:
    """d(render L*) / d(photo L*) of a map at a brow colour (central difference; the input is moved toward the inside
    of the training range so the clamp does not flatten it), kept in 0.3..2."""
    lab = np.clip(np.asarray(brow_lab, float), cmap.lo + step, cmap.hi - step)
    d = np.array([step, 0.0, 0.0])
    slope = (cmap(lab + d)[0, 0] - cmap(lab - d)[0, 0]) / (2 * step)
    return float(np.clip(slope, 0.3, 2.0))


def pick_eye(iris_srgb, cat: Catalogue, look_model=AUTO) -> tuple:
    """(eye colour 0..15, source note). With skin's learned look model (the roster's eye labels as probabilities of
    the 14 colours it knows): the colour whose catalogue render is nearest on average to the likely ones (least
    expected delta E; may be any of the 16). Without it (look_model=None): the iris colour mapped to a render colour
    (maps['eye']) and the nearest catalogue iris; Task T1 tried that as the default and it lost to the model on the
    held-out players (exact 0.353 -> 0.341, light/brown 0.898 -> 0.843, rendered dE 5.55 -> 5.79). No readable iris:
    DEFAULT_EYE."""
    if iris_srgb is None:
        return DEFAULT_EYE, 'default (no iris readable)'
    model = skin.load_look_model() if look_model is AUTO else look_model
    if model is None:
        return cat.nearest_eye(cat.maps['eye'](_lab(iris_srgb))[0]), 'irises (render map)'
    p = model.eye_scores(iris_srgb)
    d = np.linalg.norm(cat.eye_lab[:, None] - cat.eye_lab[None, :len(p)], axis=-1)
    return int(np.argmin(d @ p)), 'irises (least expected render difference)'


def pick(rgb, points, *, catalogue=AUTO, capped=None, look_model=AUTO, freckles=None, hair=None,
         words: WordColours = None, eye_words=None) -> LookColours:
    """The editor's colour values for a face picture (uint8 RGB, MediaPipe points in pixels): each photo colour is
    mapped to the render colour it should look like (Catalogue.maps) and the value whose catalogue render is nearest
    is taken. capped: whether a cap hides the hair (None = styles.cap_over_hair decides). The hair colour comes from
    the brows (maps['hair'] was fitted on brow colours); hair seen on an uncapped photo only moves its lightness when
    it differs from the brows by more than HAIR_NUDGE_GAP L*. look_model: for the eye colour (pick_eye; AUTO = skin's
    learned look model, None = without it). Raises NoCatalogue when catalogue_colours.npz is missing or lacks one of
    the five maps. The freckle pattern and amount are always written (0 and 0 without freckles): freckles =
    (pattern 0..3, amount 0..100, note), the look detectors' values (lookdetect.freckle_values, Task T2; match passes
    them), else the spot-share rule (FRECKLE_MIN on light skin). hair: (render CIELAB, note) of the hair seen on an
    uncapped photo (hairdetect.read_hair's render_lab through its hair-specific photo -> render map, Task T3; match
    passes it; render CIELAB None: no hair colour read, e.g. bald): the hair colour is the catalogue value whose render
    is nearest it; capped photos, a None render and hair=None keep the brow path above (the visible-hair lightness
    move only with hair=None). words (Task T5, hairwords' readings, match passes them): the hair colour of words.hair's
    word probabilities (words_uv, capped or not: under a cap they read the hair below the brim), when given, over
    every path above; the beard colour of words.beard's (never more than words.beard_margin steps lighter than the
    hair's word unless clear, limit_beard), when given, over the beard measure. eye_words (Task T9, an
    eyecolour.EyeWords; match passes it): the eye colour is its reading's game eye (EyeWords.read), when given, over
    pick_eye (look_model then plays no part); no iris it can read: DEFAULT_EYE."""
    if freckles is not None:
        fp, fa = int(freckles[0]), int(freckles[1])
        if not (0 <= fp <= 3 and 0 <= fa <= 100 and (fp == 0) == (fa == 0)):
            raise ValueError(f'freckle pattern / amount out of range: {freckles[:2]}')
    cat = load_catalogue() if catalogue is AUTO else catalogue
    if cat is None:
        raise NoCatalogue(f'no catalogue colours at {CATALOGUE} (make them with tools\\make_catalogue_tables.py)')
    missing = [k for k in MAP_NAMES if k not in cat.maps]
    if missing:
        raise NoCatalogue(f'the catalogue colours lack the photo -> render maps {missing} (rebuild them with '
                          'tools\\make_catalogue_tables.py)')
    rgb = np.asarray(rgb)
    points = np.asarray(points, float)
    src = {}

    sk = skin.photo_skin(rgb, points)
    target = cat.maps['skin'](_lab(sk), generic_share(_lab(sk)[0]))[0] - cat.type_shift[COMPLEXION_TYPE]
    target = target + dark_lift(_lab(sk)[0]) * np.array([1.0, *DARK_WARMTH])
    skin_u, skin_v = cat.nearest_uv('skin', target)
    complexion = tuple(COMPLEXION_AMOUNT if k == COMPLEXION_TYPE else 0 for k in range(4))

    if eye_words is not None:
        reading = eye_words.read(rgb, points)
        eye, src['eye'] = ((reading.value, f'eye words: {reading.note()}') if reading is not None else
                           (DEFAULT_EYE, 'default (no iris the eye words can read)'))
    else:
        eye, src['eye'] = pick_eye(iris_colour(rgb, points), cat, look_model)

    brow = brow_colour(rgb, points)
    brow_lab = None if brow is None else _lab(brow)

    def uv_from(name, lab):
        return cat.nearest_uv(name, cat.maps[name](lab)[0], NATURAL_V0)

    if brow_lab is None:
        brow_uv, src['brow'] = DEFAULT_HAIR_UV, 'default (no brows readable)'
    else:
        target, pale = pale_brow(cat.maps['brow'](brow_lab)[0], brow_lab[0] / max(_lab(sk)[0], 1.0))
        brow_uv = cat.nearest_uv('brow', target, NATURAL_V0)
        src['brow'] = 'brows' + (f', pale ({pale:.0%} of the way to the palest)' if pale else '')
    beard = beard_colour(rgb, points, sk)
    if beard is not None:
        beard_uv, src['beard'] = uv_from('beard', _lab(beard)), 'beard'
    elif brow_lab is not None:
        beard_uv, src['beard'] = uv_from('beard', brow_lab), 'brows (no beard seen)'
    else:
        beard_uv, src['beard'] = DEFAULT_HAIR_UV, 'default'
    if capped is None:
        from . import styles
        capped = styles.cap_over_hair(rgb, points)
    seen = hair_colour(rgb, points, sk, capped) if hair is None else None
    if hair is not None and hair[0] is not None and not capped:
        hair_uv = cat.nearest_uv('hair', np.asarray(hair[0], float), NATURAL_V0)
        src['hair'] = f'the hair seen ({hair[1]})'
    elif brow_lab is None:
        hair_uv, src['hair'] = DEFAULT_HAIR_UV, 'default (no brows readable)'
    else:
        target = cat.maps['hair'](brow_lab)[0]
        src['hair'] = ('brows (cap)' if capped else f'brows (no hair colour: {hair[1]})' if hair is not None
                       else 'brows (no hair seen)' if seen is None else 'brows')
        if seen is not None:
            gap = float(_lab(seen)[0] - brow_lab[0])
            if abs(gap) > HAIR_NUDGE_GAP:
                target = target + np.array([hair_lightness_slope(cat.maps['hair'], brow_lab) * gap, 0.0, 0.0])
                src['hair'] = f'brows, lightness moved by the visible hair ({gap:+.0f} L*)'
        hair_uv = cat.nearest_uv('hair', target, NATURAL_V0)
    if words is not None and words.hair:
        hair_uv = shade_uv(words.hair, words_uv(words.hair, words.anchors['hair'], cat, 'hair', words.decide['hair']),
                           words.decide['hair'], cat, 'hair')
        src['hair'] = _decided(words.hair, words.decide['hair'], hair_uv, cat, 'hair', words.cuts) + \
            f', {words.hair_note}'
    if words is not None and words.beard:
        hair_word = (max(words.hair, key=words.hair.get) if words.hair else
                     colour_word(cat.lab('hair', *hair_uv), 'hair', words.cuts['hair']))
        beard_p = limit_beard(words.beard, hair_word, words.beard_margin, words.beard_clear)
        beard_p = WordProbs(beard_p, getattr(words.beard, 'target', None), getattr(words.beard, 'renders', None))
        beard_uv = shade_uv(beard_p, words_uv(beard_p, words.anchors['beard'], cat, 'beard', words.decide['beard']),
                            words.decide['beard'], cat, 'beard')
        src['beard'] = (_decided(beard_p, words.decide['beard'], beard_uv, cat, 'beard', words.cuts) +
                        f', {words.beard_note}' + ('' if beard_p == words.beard else
                                                   f'; not lighter than the hair ({hair_word}) by more than '
                                                   f'{words.beard_margin} step(s)'))

    if freckles is None:
        share = freckle_share(rgb, points)
        freckled = _lab(sk)[0] > FRECKLE_MIN_L and share > FRECKLE_MIN
        src['freckles'] = f'cheek spot share {share:.3f}'
        fp, fa = (FRECKLE_PATTERN, FRECKLE_ON_AMOUNT) if freckled else (0, 0)
    else:
        src['freckles'] = str(freckles[2])
    return LookColours(skin_u=skin_u, skin_v=skin_v, complexion=complexion, eye=eye,
                       brow_u=brow_uv[0], brow_v=brow_uv[1], beard_u=beard_uv[0], beard_v=beard_uv[1],
                       hair_u=hair_uv[0], hair_v=hair_uv[1], freckles=fp, freckle_amount=fa, sources=src)
