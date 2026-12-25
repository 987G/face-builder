"""Hair and beard read from a photo in the words our labellers used (Face Scan v2, Task T5).

The hair model (hairdetect, Task T3) was learned on celebrity photos; its colour, amount and cap calls did not carry
over to real player photos. We labelled real photos by eye (evidence\\v2-vlabels3: capless Commons photos, the hair
below the brim of capped MLB headshots, beards), and tools\\train_capcolour.py learns small classifiers from the
numbers below to those words (facescan\\data\\hair_words.npz, gitignored):
- hair colour, capless photo: colour statistics of the hair model's sure hair pixels (all, and above the brows);
- hair colour under a cap: the same of the hair the model sees in the band beside the face below the brim (temples,
  sideburns, by the ears) and of the clearly dark pixels there;
- every colour set also reads the photo (cheek skin, background, the picture's average colour cast, brows), so a
  colour is judged against the photo's own light;
- texture (straight ... braids), amount (bald ... long), a cap the hair model missed, the length of hair below a
  brim: the hair mask's geometry (hairdetect.hair_geometry), its texture on a finer canvas (band energies, how
  aligned the strands are, highlight density, outline roughness) and the crown band's colour and edges;
- beard colour and coverage: the lower face in the catalogue's face frame (catalogue_match.photo_frame): colour
  statistics of the pixels darker than the cheek skin where the game's beards grow, and per zone how much darker than
  the clean-shaven head the photo is.
Every feature is computed by the same code at training time and in match.
"""
from dataclasses import dataclass, field
from typing import Optional
from pathlib import Path

import numpy as np

from . import hairdetect as hd, skin

MODEL = Path(__file__).resolve().parent / 'data' / 'hair_words.npz'
AMOUNT_WORDS = ('bald', 'shaved', 'receding', 'short', 'medium', 'long')
TEXTURE_WORDS = ('straight', 'wavy', 'curly', 'coily', 'twists_or_dreads')   # (braids: twists_or_dreads, 2 labels)
# detector -> the feature set it reads (hair_features / beard_features)
DETECTOR_SETS = {'capless_colour': 'capless_colour', 'capped_colour': 'capped_colour', 'beard_colour': 'beard',
                 'amount': 'amount', 'texture': 'texture', 'cap': 'cap', 'brim': 'brim',
                 'bangs': 'texture'}                         # bangs: Task T6, learned on CelebA's Bangs

# ---- colour statistics ----------------------------------------------------------------------------------------------
WORD_HAIR_P = 0.5                 # hair pixels: likeliest class hair, with at least this probability
SIDE_P = 0.3                      # beside the face under a brim: hair at this probability already counts
WORD_MIN_PX = 8                   # fewer pixels than this: no statistics (all zero, count 0)
SIDE_ROWS = (-0.25, 0.35)         # the band beside the face: from this far (u) over the brows' top to this far under
                                  # the ear's bottom ...
SIDE_BAND = (-0.15, 0.45)         # ... and from this far inside the face outline to this far outside it (eye distances)
DARK_HAIR = 12.0                  # a pixel there this much darker (L*) than both the cheek skin and the background
STAT_NAMES = ('n', 'L10', 'L25', 'L50', 'L75', 'L90', 'a50', 'b50', 'C50', 'C_bright', 'a_bright', 'b_bright',
              'dL50', 'dL90', 'da', 'db', 'cast_a', 'cast_b')
PHOTO_NAMES = ('skin_L', 'skin_a', 'skin_b', 'bg_L', 'bg_a', 'bg_b', 'grey_a', 'grey_b', 'log_eye_px', 'brow_L',
               'brow_a', 'brow_b', 'brow_dL', 'brow_seen')


def colour_stats(lab, skin_lab, cast_ab) -> np.ndarray:
    """(len(STAT_NAMES),) of pixels (N, 3) CIELAB: log count, L* quantiles, median a* / b* and chroma, the colour of
    the brighter quarter (where dark brown shows its brown), and the median against the cheek skin and against the
    photo's colour cast. Under WORD_MIN_PX pixels: zeros."""
    lab = np.asarray(lab, float).reshape(-1, 3)
    if len(lab) < WORD_MIN_PX:
        return np.zeros(len(STAT_NAMES))
    L, a, b = lab[:, 0], lab[:, 1], lab[:, 2]
    q = np.percentile(L, [10, 25, 50, 75, 90])
    bright = L >= q[3]
    a50, b50 = float(np.median(a)), float(np.median(b))
    ab, bb = float(a[bright].mean()), float(b[bright].mean())
    sk = np.asarray(skin_lab, float)
    return np.array([np.log1p(len(lab)), *q, a50, b50, np.hypot(a50, b50), np.hypot(ab, bb), ab, bb,
                     q[2] - sk[0], q[4] - sk[0], a50 - sk[1], b50 - sk[2], a50 - cast_ab[0], b50 - cast_ab[1]])


def canvas_lab(cv) -> np.ndarray:
    return skin._lab(np.asarray(cv.rgb, float))


def photo_vector(cv, brow_srgb) -> np.ndarray:
    """(len(PHOTO_NAMES),): the photo's own light: cheek skin, background (hairdetect.background_lab), the average
    colour of the seen canvas (grey world), the face's size in the picture (log of the eyes' outer corners' distance in
    picture pixels) and the brows' colour (lookcolour.brow_colour; the skin's when unreadable)."""
    lab = canvas_lab(cv)
    sk = skin._lab(np.asarray(cv.skin, float))
    bg = hd.background_lab(lab, cv.seen)
    grey = lab[cv.seen][:, 1:].mean(0) if cv.seen.any() else np.zeros(2)
    eye_px = hd.CANVAS_D / max(float(np.hypot(*cv.m[:, 0])), 1e-9)
    br = sk if brow_srgb is None else skin._lab(np.clip(np.asarray(brow_srgb, float), 0, 1))
    return np.array([*sk, *bg, *grey, np.log(eye_px), *br, br[0] - sk[0], float(brow_srgb is not None)])


def _hair_p(P):
    return P[..., hd.PIXEL_CLASSES.index('hair')]


def _argmax(P, name):
    return np.argmax(P, -1) == hd.PIXEL_CLASSES.index(name)


def sure_hair(cv, P) -> np.ndarray:
    """(H, W) bool: likeliest class hair at WORD_HAIR_P or more, seen, one pixel in from the mask's edge."""
    import cv2
    m = (_argmax(P, 'hair') & (_hair_p(P) >= WORD_HAIR_P) & cv.seen).astype(np.uint8)
    return cv2.erode(m, np.ones((3, 3), np.uint8)).astype(bool)


def side_band(cv, crown_u) -> np.ndarray:
    """(H, W) bool: the band beside the face a brim leaves free (SIDE_ROWS, SIDE_BAND) and outside the eyes' outer
    corners (the face outline's top runs just over the brows: without that the forehead under the brim counted too):
    temples, sideburns, ears."""
    from .catalogue_match import SIDE_EAR_U
    eye_y, u, xa, xb, brow_y, crown_y = hd._frame(cv.q, crown_u)
    d = hd._signed_distance(hd._polygon(cv.q, hd.FACE_OVAL)) / hd.CANVAS_D
    rows = np.zeros(d.shape, bool)
    rows[hd._rows(brow_y + SIDE_ROWS[0] * u, eye_y + (SIDE_EAR_U + SIDE_ROWS[1]) * u)] = True
    rows[:, hd._cols(xa, xb)] = False
    return rows & (d >= SIDE_BAND[0]) & (d <= SIDE_BAND[1]) & cv.seen


def capless_colour_features(cv, P, crown_u, photo) -> np.ndarray:
    """Colour statistics of the sure hair pixels, of those above the brows' top, and the photo vector."""
    lab = canvas_lab(cv)
    sk, cast = photo[0:3], photo[6:8]
    hair = sure_hair(cv, P)
    eye_y, u, xa, xb, brow_y, crown_y = hd._frame(cv.q, crown_u)
    top = hair.copy()
    top[hd._rows(brow_y - 0.05 * u, hd.CANVAS_H)] = False
    return np.concatenate([colour_stats(lab[hair], sk, cast), colour_stats(lab[top], sk, cast), photo])


def capped_colour_features(cv, P, crown_u, photo) -> np.ndarray:
    """Colour statistics, in the band beside the face under the brim, of the hair the model sees there (not hat) and of
    the clearly dark pixels (DARK_HAIR under the skin and the background), and the photo vector."""
    lab = canvas_lab(cv)
    sk, bg, cast = photo[0:3], photo[3:6], photo[6:8]
    band = side_band(cv, crown_u) & ~_argmax(P, 'hat')
    hair = band & (_argmax(P, 'hair') | (_hair_p(P) >= SIDE_P))
    dark = band & (lab[..., 0] <= min(sk[0], bg[0]) - DARK_HAIR)
    return np.concatenate([colour_stats(lab[hair], sk, cast), colour_stats(lab[dark], sk, cast), photo])


# ---- texture, amount, cap, hair below a brim -------------------------------------------------------------------------
TEX_SCALE = 2                     # texture is read on a canvas this many times finer than hairdetect's
TEX_BLURS = (0.7, 1.4, 2.8, 5.6)  # Gaussian blurs (fine canvas px): the band energies between them
TEX_TENSOR = (2.0, 5.0)           # structure tensor windows (fine canvas px): how aligned the strands are
TEXTURE_NAMES = ('tex_px', 'band_1', 'band_2', 'band_3', 'band_ratio', 'coherence_1', 'coherence_2', 'highlights',
                 'roughness', 'solidity', 'log_scale')
CAP_NAMES = ('cap_share', 'hat_mean', 'hat_20', 'hair_share', 'skin_share', 'other_share', 'band_L', 'band_a',
             'band_b', 'band_C', 'band_L_sd', 'band_dL_skin', 'edge_max', 'edge_row', 'hair_below_dL')
BRIM_NAMES = ('back', 'side', 'dark_low', 'dark_below_ear', 'dark_ear', 'hair_below_ear', 'hair_ear')


def texture_features(rgb, points, cv, P) -> np.ndarray:
    """(len(TEXTURE_NAMES),): the sure hair seen on a canvas TEX_SCALE times finer: L* band energies between the
    TEX_BLURS (mean absolute difference of successive blurs) and the finest over the coarsest, the structure tensor's
    coherence at the TEX_TENSOR windows (straight strands line up, coils do not), the share of local highlights, the hair
    outline's roughness (perimeter over its hull's) and solidity, and the picture's scale (picture px per fine px)."""
    import cv2
    k = TEX_SCALE
    m = cv.m * k
    rgb = np.ascontiguousarray(rgb, np.uint8)
    img = cv2.warpAffine(rgb, m, (hd.CANVAS_W * k, hd.CANVAS_H * k), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
    hair = sure_hair(cv, P).astype(np.uint8)
    fine = cv2.resize(hair, (hd.CANVAS_W * k, hd.CANVAS_H * k), interpolation=cv2.INTER_NEAREST)
    fine = cv2.erode(fine, np.ones((3, 3), np.uint8)).astype(bool)
    scale = 1.0 / max(float(np.hypot(*m[:, 0])), 1e-9)
    out = np.zeros(len(TEXTURE_NAMES))
    out[-1] = np.log(scale)
    if fine.sum() < 4 * WORD_MIN_PX:
        return out
    L = skin._lab(img.astype(np.float32) / 255.0)[..., 0].astype(np.float32)
    blurs = [cv2.GaussianBlur(L, (0, 0), s) for s in TEX_BLURS]
    bands = [float(np.abs(blurs[i] - blurs[i + 1])[fine].mean()) for i in range(len(TEX_BLURS) - 1)]
    coh = []
    gx = cv2.Sobel(blurs[0], cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blurs[0], cv2.CV_32F, 0, 1, ksize=3)
    for s in TEX_TENSOR:
        jxx, jyy, jxy = (cv2.GaussianBlur(a, (0, 0), s) for a in (gx * gx, gy * gy, gx * gy))
        c = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / np.maximum(jxx + jyy, 1e-6)
        coh.append(float(c[fine].mean()))
    peak = (blurs[0] >= cv2.dilate(blurs[0], np.ones((3, 3), np.uint8))) & (blurs[0] > blurs[2] + 1.0)
    contours, _ = cv2.findContours(hair, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    rough, solid = 1.0, 1.0
    if contours:
        c = max(contours, key=cv2.contourArea)
        hull = cv2.convexHull(c)
        rough = cv2.arcLength(c, True) / max(cv2.arcLength(hull, True), 1e-6)
        solid = cv2.contourArea(c) / max(cv2.contourArea(hull), 1e-6)
    out[:-1] = [np.log1p(fine.sum()), *bands, bands[0] / max(bands[-1], 1e-6), *coh, float(peak[fine].mean()),
                rough, solid]
    return out


def cap_features(cv, P, crown_u, photo) -> np.ndarray:
    """(len(CAP_NAMES),): the crown band a cap covers (hairdetect.crown_band): the hair model's hat share and mean hat
    probability, its class shares, the band's colour (median, spread, against the skin), the strongest change of
    lightness down the band (a brim's edge) and where it is (u over the brows), and how much lighter the band is than
    the hair beside the face."""
    import cv2
    lab = canvas_lab(cv)
    rows, cols = hd.crown_band(cv.q, crown_u)
    s = cv.seen[rows, cols]
    out = np.zeros(len(CAP_NAMES))
    out[0] = hd.cap_share(P, cv.seen, cv.q, crown_u)
    if not s.any():
        return out
    Pb = P[rows, cols][s]
    k = np.argmax(Pb, -1)
    band = lab[rows, cols][s]
    sk = photo[0:3]
    L = cv2.GaussianBlur(lab[..., 0].astype(np.float32), (0, 0), 1.0)
    prof = np.abs(np.diff(L[rows, cols].mean(1)))
    eye_y, u, xa, xb, brow_y, crown_y = hd._frame(cv.q, crown_u)
    j = int(np.argmax(prof)) if len(prof) else 0
    start = rows.start or 0
    side = capped_colour_features(cv, P, crown_u, photo)
    hair_L = side[STAT_NAMES.index('L50')] if side[0] > 0 else sk[0]
    med = np.median(band, 0)
    out[1:] = [float(Pb[:, 3].mean()), float((Pb[:, 3] >= 0.2).mean()), float((k == 2).mean()), float((k == 1).mean()),
               float((k == 0).mean()), *med, float(np.hypot(med[1], med[2])), float(band[:, 0].std()),
               float(med[0] - sk[0]), float(prof.max()) if len(prof) else 0.0, (brow_y - (start + j + 0.5)) / u,
               float(med[0] - hair_L)]
    return out


def brim_features(cv, P, crown_u, photo, geometry) -> np.ndarray:
    """(len(BRIM_NAMES),): how far hair hangs below a brim: hairdetect's fall below the ears and side share, the lowest
    clearly dark pixel beside the face (u under the ear's bottom; -1 none) and the dark / hair share of the band beside
    the face under and at the ears."""
    from .catalogue_match import SIDE_EAR_U
    lab = canvas_lab(cv)
    sk, bg = photo[0:3], photo[3:6]
    eye_y, u, xa, xb, brow_y, crown_y = hd._frame(cv.q, crown_u)
    ear = eye_y + SIDE_EAR_U * u
    d = hd._signed_distance(hd._polygon(cv.q, hd.FACE_OVAL)) / hd.CANVAS_D
    beside = (d >= 0.0) & (d <= SIDE_BAND[1]) & cv.seen & ~_argmax(P, 'hat')
    dark = beside & (lab[..., 0] <= min(sk[0], bg[0]) - DARK_HAIR)
    hair = beside & (_argmax(P, 'hair') | (_hair_p(P) >= SIDE_P))
    yy = np.nonzero(dark.any(1))[0]
    yy = yy[yy > eye_y]
    low = (float(yy.max()) - ear) / u if len(yy) else -1.0

    def share(m, a, b):
        r = hd._rows(a, b)
        sel = beside[r]
        return float(m[r][sel].mean()) if sel.any() else 0.0
    return np.array([geometry[9], geometry[10], low, share(dark, ear, ear + 0.5 * u), share(dark, eye_y, ear),
                     share(hair, ear, ear + 0.5 * u), share(hair, eye_y, ear)])


def hair_features(rgb, points, reading, brow_srgb, crown_u) -> dict:
    """{feature set: (K,) vector} of a photo and its hairdetect reading (read_hair): capless_colour, capped_colour,
    texture, amount (geometry, amount probabilities, texture), cap, brim."""
    cv, P = reading.canvas, reading.proba
    photo = photo_vector(cv, brow_srgb)
    tex = texture_features(rgb, points, cv, P)
    pa = reading.proba_amount if reading.proba_amount is not None else np.zeros(len(hd.AMOUNTS))
    return {'capless_colour': capless_colour_features(cv, P, crown_u, photo),
            'capped_colour': capped_colour_features(cv, P, crown_u, photo),
            'texture': np.concatenate([tex, reading.geometry, photo[0:3]]),
            'amount': np.concatenate([reading.geometry, pa, tex]),
            'cap': cap_features(cv, P, crown_u, photo),
            'brim': brim_features(cv, P, crown_u, photo, reading.geometry)}


# ---- beard ----------------------------------------------------------------------------------------------------------
BEARD_HAIR = 0.5                  # beard pixels: hair map (catalogue_match.FH_RAMP) at least this ...
BEARD_FAINT = 0.25                # ... faint beard pixels: this much darker than the clean-shaven head's
COVER_ZONES = ('moustache', 'chin', 'cheek', 'jaw_low', 'past_jaw')
COVER_HAIR = 0.3                  # a zone pixel is covered when the photo adds this much hair over the clean head
MOUTH_CORNERS = (61, 291)


def cover_zones(cat) -> dict:
    """{zone: (FRAME, FRAME) bool}: the catalogue's moustache, chin and past_jaw zones, and its jaw zone cut at the
    mouth corners' height into cheek (above) and jaw_low (below)."""
    from .catalogue_match import FRAME
    key = ('cover_zones',)
    if key not in cat.cache:
        z = cat.zones
        y = float(np.asarray(cat.fh_points)[list(MOUTH_CORNERS), 1].mean())
        rows = np.arange(FRAME)[:, None] * np.ones((1, FRAME))
        cat.cache[key] = {'moustache': z['moustache'], 'chin': z['chin'], 'cheek': z['jaw'] & (rows < y),
                          'jaw_low': z['jaw'] & (rows >= y), 'past_jaw': z['past_jaw']}
    return cat.cache[key]


def photo_cover(face, cat) -> np.ndarray:
    """(len(COVER_ZONES),): share of each zone's seen pixels where the photo adds COVER_HAIR hair over the clean head."""
    from .catalogue_match import FH_RAMP, _hairness
    added = _hairness(face.fh_dark, FH_RAMP) - _hairness(cat.fh_base, FH_RAMP)
    w = face.fh_weight > 0.5
    out = []
    for name in COVER_ZONES:
        sel = cover_zones(cat)[name] & w
        out.append(float((added[sel] >= COVER_HAIR).mean()) if sel.any() else 0.0)
    return np.array(out)


def beard_features(face, cat, photo) -> np.ndarray:
    """Colour statistics of the beard pixels (inside the face outline where the game's beards grow, seen, hair map
    BEARD_HAIR; not past the jaw, where the collar is) and of the faint ones (BEARD_FAINT over the clean head), the
    zone coverage (photo_cover) and the photo vector."""
    from .catalogue_match import FH_RAMP, _hairness
    lab = skin._lab(np.asarray(face.fh_rgb, float))
    sk, cast = photo[0:3], photo[6:8]
    H = _hairness(face.fh_dark, FH_RAMP)
    z = cat.zones
    zone = z['beard'] & (z['moustache'] | z['chin'] | z['jaw']) & (face.fh_weight > 0.5)
    beard = zone & (H >= BEARD_HAIR)
    faint = zone & (H - _hairness(cat.fh_base, FH_RAMP) >= BEARD_FAINT)
    return np.concatenate([colour_stats(lab[beard], sk, cast), colour_stats(lab[faint], sk, cast),
                           photo_cover(face, cat), photo])


_COLOUR_SIZE = 2 * len(STAT_NAMES) + len(PHOTO_NAMES)
FEATURE_SIZES = {'capless_colour': _COLOUR_SIZE, 'capped_colour': _COLOUR_SIZE,
                 'texture': len(TEXTURE_NAMES) + len(hd.GEOMETRY_NAMES) + 3,
                 'amount': len(hd.GEOMETRY_NAMES) + len(hd.AMOUNTS) + len(TEXTURE_NAMES), 'cap': len(CAP_NAMES),
                 'brim': len(BRIM_NAMES), 'beard': 2 * len(STAT_NAMES) + len(COVER_ZONES) + len(PHOTO_NAMES)}


# ---- fingerprint ----------------------------------------------------------------------------------------------------

def code_parts(roots) -> dict:
    """{'module.name': source or repr}: the given functions and every facescan function, class and constant they reach,
    however deep (as lookdetect._feature_parts: names resolved in the function's own module and in the facescan modules
    it names, lazy imports included)."""
    import importlib
    import importlib.util
    import inspect
    import sys
    import types
    from .lookdetect import _CONSTANT_TYPES, _code_names
    parts, todo, seen = {}, list(roots), set()
    for f in todo:
        parts[f'{f.__module__}.{f.__name__}'] = inspect.getsource(f)
    while todo:
        f = todo.pop()
        if id(f) in seen:
            continue
        seen.add(id(f))
        names = _code_names(f.__code__)
        mods, modnames = [sys.modules[f.__module__]], set()
        for n in names:
            v = f.__globals__.get(n)
            if isinstance(v, types.ModuleType):
                modnames.add(n)
                if v.__name__.startswith('facescan'):
                    mods.append(v)
            elif n.isidentifier() and not n.startswith('_') and importlib.util.find_spec(f'facescan.{n}'):
                modnames.add(n)
                mods.append(importlib.import_module(f'facescan.{n}'))
        for n in sorted(names - modnames):
            for m in mods:
                if n not in vars(m):
                    continue
                v = vars(m)[n]
                v = getattr(v, '__wrapped__', v) if callable(v) else v
                key = f'{m.__name__}.{n}'
                if isinstance(v, types.FunctionType) and v.__module__.startswith('facescan'):
                    parts[key] = inspect.getsource(v)
                    todo.append(v)
                elif isinstance(v, type) and v.__module__.startswith('facescan'):
                    parts[key] = inspect.getsource(v)
                elif isinstance(v, _CONSTANT_TYPES):
                    parts[key] = repr(v)
    return parts


def feature_fingerprint() -> str:
    """16 hex digits over the feature code (code_parts of everything that turns a photo into these features: the hair
    model's reading, the brows, the face frame) and the arrays of the files the features read (the hair model and the
    catalogue's style maps): a word model made on other features is refused."""
    import hashlib
    from . import catalogue_match as cm, lookcolour
    from .lookdetect import _catalogue_digest
    h = hashlib.sha256()
    roots = [hair_features, beard_features, photo_vector, hd.read_hair, cm.photo_frame, cm.load_catalogue,
             lookcolour.brow_colour]
    for key, text in sorted(code_parts(roots).items()):
        h.update(key.encode() + b'\0' + text.encode() + b'\0')
    for path in (hd.MODEL, cm.CATALOGUE):
        h.update(_catalogue_digest(path).encode())
    return h.hexdigest()[:16]


# ---- the model ------------------------------------------------------------------------------------------------------
NEVER = float('inf')


@dataclass
class HairWords:
    """tools\\train_capcolour.py's model (every choice made on training + validation players)."""
    detectors: dict               # name -> lookdetect.Detector over DETECTOR_SETS[name]; 'cap' / 'brim' may be missing
    anchors: dict                 # 'hair' / 'beard' -> {colour word: (U, V)} (fine and merged words)
    cuts: dict                    # 'hair' / 'beard' -> lightness cuts (lookcolour.colour_word)
    decide: dict                  # 'capless' / 'capped' / 'beard' -> a decision (lookcolour.parse_decide)
    capped_min_px: float          # under a cap: the capped colour model when the band beside the face shows this many
                                  # hair pixels, else the brows (lookcolour's brow path)
    beard_margin: int             # lookcolour.limit_beard
    beard_clear: float
    cap_min: float = NEVER        # P(cap) from which a cap the hair model missed is called
    brim_min: float = NEVER       # P(medium or long below the brim) from which a capped photo gets that length
    cap_sure: float = NEVER       # the hair model's hat share from which its cap stands alone (look check 4) ...
    cap_agree: float = 0.0        # ... under it, its cap counts only when P(cap) reaches this (0: always, as T3)
    notes: dict = field(default_factory=dict)
    renders: Optional[dict] = None   # T6 look-5 follow-up: {grid: {word: ((U, V), ...)}} the captured renders 2 of 3
                                  # labellers named with the word (the shade within the word); None: anchors only
    maps: Optional[dict] = None   # {grid: (3, K)}: the shade's photo -> render map (photo_render)

    def photo_render(self, grid: str, lab) -> np.ndarray:
        """A photo colour (CIELAB) mapped onto the game's renders. maps[grid] (3, K) (T8, from the labelled pairs):
        rows photo L*, render L*, chroma ratio at the words' medians: L* piecewise linear through them and on past the
        ends with the end slopes, hue kept, chroma times the ratio (warm light hair stays warm). (3, 2, K) (T6): the
        anchors' per-channel quantile maps."""
        m = np.asarray(self.maps[grid], float)
        lab = np.asarray(lab, float)
        if m.ndim == 3:
            return np.array([np.interp(lab[k], m[k][0], m[k][1]) for k in range(3)])
        xs, ys, ratio = m
        L = np.interp(lab[0], xs, ys)
        if lab[0] < xs[0] or lab[0] > xs[-1]:                     # past the ends: the end segment's slope
            i = 0 if lab[0] < xs[0] else -2
            L = ys[i] + (lab[0] - xs[i]) * (ys[i + 1] - ys[i]) / max(xs[i + 1] - xs[i], 1e-9)
        k = np.interp(lab[0], xs, ratio)
        return np.array([float(np.clip(L, 0.0, 100.0)), k * lab[1], k * lab[2]])

    def colour_probs(self, grid: str, proba: dict, lab):
        """proba as lookcolour.WordProbs carrying the mapped photo colour and the renders when the model has them and
        the photo's colour was read (lab not None); else proba as it is."""
        from .lookcolour import WordProbs
        if proba is None or lab is None or not self.maps or not self.renders:
            return proba
        return WordProbs(proba, self.photo_render(grid, lab), self.renders[grid])

    def capped(self, reading, cap_p: float) -> bool:
        """The cap decision of both models: hairdetect's hat share at cap_sure, or its own cap (cap share at its cut)
        with P(cap) at cap_agree, or P(cap) alone at cap_min (a cap the hair model missed)."""
        return bool(reading.cap_share >= self.cap_sure or (reading.capped and cap_p >= self.cap_agree)
                    or cap_p >= self.cap_min)

    def to_arrays(self) -> dict:
        out = {'features_hash': np.array(feature_fingerprint()), 'detector_names': np.array(sorted(self.detectors))}
        for name, det in self.detectors.items():
            out.update(det.to_arrays(name))
        for grid in ('hair', 'beard'):
            words = sorted(self.anchors[grid])
            out[f'{grid}_anchor_words'] = np.array(words)
            out[f'{grid}_anchor_uv'] = np.array([self.anchors[grid][w] for w in words], np.int64)
            out[f'{grid}_cuts'] = np.asarray(self.cuts[grid], float)
        out['decide_names'] = np.array(sorted(self.decide))
        out['decide'] = np.array([self.decide[k] for k in sorted(self.decide)])
        for name in ('capped_min_px', 'beard_margin', 'beard_clear', 'cap_min', 'brim_min', 'cap_sure', 'cap_agree'):
            out[name] = np.float64(getattr(self, name))
        if self.renders and self.maps:
            for grid in ('hair', 'beard'):
                words = sorted(self.renders[grid])
                out[f'{grid}_render_words'] = np.array(words)
                for w in words:
                    out[f'{grid}_renders_{w}'] = np.array(self.renders[grid][w], np.int64).reshape(-1, 2)
                out[f'{grid}_map'] = np.asarray(self.maps[grid], float)
        return out

    @classmethod
    def from_arrays(cls, z) -> 'HairWords':
        from .lookdetect import Detector
        files = getattr(z, 'files', z)
        if 'features_hash' not in files or str(z['features_hash']) != feature_fingerprint():
            raise FileNotFoundError(f'{MODEL} was made for other features: run tools\\train_capcolour.py again')
        dets = {str(n): Detector.from_arrays(z, str(n)) for n in z['detector_names']}
        anchors = {g: {str(w): tuple(int(x) for x in uv) for w, uv in zip(z[f'{g}_anchor_words'], z[f'{g}_anchor_uv'])}
                   for g in ('hair', 'beard')}
        return cls(dets, anchors, {g: tuple(float(c) for c in z[f'{g}_cuts']) for g in ('hair', 'beard')},
                   {str(k): str(v) for k, v in zip(z['decide_names'], z['decide'])}, float(z['capped_min_px']),
                   int(z['beard_margin']), float(z['beard_clear']), float(z['cap_min']), float(z['brim_min']),
                   float(z['cap_sure']) if 'cap_sure' in files else NEVER,
                   float(z['cap_agree']) if 'cap_agree' in files else 0.0,
                   renders={g: {str(w): tuple(tuple(int(x) for x in uv) for uv in z[f'{g}_renders_{w}'])
                                for w in z[f'{g}_render_words']} for g in ('hair', 'beard')}
                   if 'hair_render_words' in files else None,
                   maps={g: np.asarray(z[f'{g}_map'], float) for g in ('hair', 'beard')} if 'hair_map' in files else None)


_loaded = {}


def load_words(path: Path = None) -> HairWords:
    """The trained word model (MODEL by default; cached while the file is unchanged). FileNotFoundError when missing
    or made for other features."""
    path = Path(MODEL if path is None else path)
    if not path.is_file():
        raise FileNotFoundError(f'{path} is missing: run tools\\train_capcolour.py')
    st = path.stat()
    key = (str(path.resolve()), st.st_size, st.st_mtime_ns)
    if key not in _loaded:
        with np.load(path, allow_pickle=False) as z:
            _loaded[key] = HairWords.from_arrays({k: z[k] for k in z.files})
    return _loaded[key]


# ---- reading a photo ------------------------------------------------------------------------------------------------
AMOUNT_CLASS = {'bald': 'bald', 'shaved': 'buzz', 'receding': 'receding', 'short': 'short', 'medium': 'medium',
                'long': 'long'}                  # amount word -> hairdetect's style class (HAIR_CLASSES)
BRIM_CLASS = 'medium'                            # hair hanging below a brim: a medium style (it covers the ears)


def _call(det, x) -> tuple:
    """(class, {class: probability}) of one feature vector (the detector's lean margin applied)."""
    cls, p = det.call(x)
    return cls, {c: float(v) for c, v in zip(det.classes, p)}


def _call_any_size(det, x) -> tuple:
    """_call of the beard colour detector, learned on MLB headshots alone, with the picture's size (PHOTO_NAMES'
    log_eye_px, in the vector's last block) put at the training mean: the headshots are all one size (sd 0.05), so a
    face twice as big stood 13 sd out and read grey for that alone (look 8). The detector of the hair below a brim has
    the same flaw and is left as it was (evidence\\v2-look8-haircolour\\size_shift.py)."""
    x = np.array(x, float)
    j = len(x) - len(PHOTO_NAMES) + PHOTO_NAMES.index('log_eye_px')
    x[j] = det.mu[j]
    return _call(det, x)


@dataclass
class WordsReading:
    """What the word model read from a photo's hair."""
    capped: bool                  # hairdetect's cap, or a cap it missed (P(cap) >= HairWords.cap_min)
    cap_p: float                  # P(cap) of the missed-cap detector (0 without it)
    colour: dict                  # hair colour word -> probability; None: no colour read (the brows decide)
    colour_from: str              # 'capless' / 'capped' (the colour detector used) / 'brows'
    side_px: int                  # hair pixels in the band beside the face under a brim
    amount: str                   # AMOUNT_WORDS
    amount_p: dict
    texture: str                  # TEXTURE_WORDS
    texture_p: dict
    brim: str                     # under a cap: 'medium_or_long' / 'short'; '' without a cap
    brim_p: float
    bangs: bool = None            # Task T6: hair over the forehead (the bangs detector, capless photos); None: not read
    bangs_p: float = None         # its P(bangs)
    net: bool = False             # looknet read the amount, texture, colour and bangs from the picture itself

    def hair_class(self, bangs: bool) -> str:
        """hairdetect's style class: under a cap BRIM_CLASS for hair below the brim, else short; without one the
        amount's class (AMOUNT_CLASS), '+bangs' (hairdetect's bangs) on short / medium / long."""
        if self.capped:
            return BRIM_CLASS if self.brim == 'medium_or_long' else 'short'
        cls = AMOUNT_CLASS[self.amount]
        return cls + ('+bangs' if bangs and cls in ('short', 'medium', 'long') else '')

    def note(self) -> str:
        """The decisions, each with its own probability beside it (look check 4: never the likeliest word when a lean
        decided otherwise); lookcolour.pick says the colour with the value it wrote."""
        if self.capped:
            p = self.brim_p if self.brim == 'medium_or_long' else 1.0 - self.brim_p
            return f'hair below the brim {self.brim} (p={p:.2f}), {self.side_px} hair px beside the face'
        bangs = '' if self.bangs is None else (
            f", bangs {'yes' if self.bangs else 'no'} (p={self.bangs_p if self.bangs else 1 - self.bangs_p:.2f})")
        return (f'amount {self.amount} (p={self.amount_p.get(self.amount, 0.0):.2f}), texture {self.texture} '
                f'(p={self.texture_p.get(self.texture, 0.0):.2f})' + bangs)


def read_words(rgb, points, reading, brow_srgb, model: HairWords, crown_u: float) -> WordsReading:
    """The word model on a photo and its hairdetect reading (read_hair; brow_srgb: lookcolour.brow_colour): the cap
    (HairWords.capped: both models), the hair colour (no cap: the capless detector; a cap: the capped one when the
    band beside the face shows capped_min_px hair pixels, else none: the brows), the amount and texture, the hair
    below a brim (P >= brim_min)."""
    f = hair_features(rgb, points, reading, brow_srgb, crown_u)
    cap_p = float(model.detectors['cap'].proba(f['cap'])[0][1]) if 'cap' in model.detectors else 0.0
    capped = model.capped(reading, cap_p)
    side_px = int(np.expm1(f['capped_colour'][0]).round())
    colour, src = None, 'brows'
    if not capped:
        colour, src = _call(model.detectors['capless_colour'], f['capless_colour'])[1], 'capless'
    elif side_px >= model.capped_min_px:
        colour, src = _call(model.detectors['capped_colour'], f['capped_colour'])[1], 'capped'
    # T6 look-5 follow-up: this photo's own colour, for the shade within the word; capless only (fix round 1: the band
    # beside the face under a brim is far darker than the capless hair the map was made from, so the anchor stays)
    if src == 'capless':
        colour = model.colour_probs('hair', colour, stats_lab(f['capless_colour']))
    amount, amount_p = _call(model.detectors['amount'], f['amount'])
    texture, texture_p = _call(model.detectors['texture'], f['texture'])
    brim, brim_p = '', 0.0
    if capped:
        brim_p = float(model.detectors['brim'].proba(f['brim'])[0][1]) if 'brim' in model.detectors else 0.0
        brim = 'medium_or_long' if brim_p >= model.brim_min else 'short'
    bangs = bangs_p = None
    if not capped and 'bangs' in model.detectors:
        call, p = model.detectors['bangs'].call(f['texture'])
        bangs, bangs_p = call == 'yes', float(p[list(model.detectors['bangs'].classes).index('yes')])
    return WordsReading(capped, cap_p, colour, src, side_px, amount, amount_p, texture, texture_p, brim, brim_p,
                        bangs, bangs_p)


def read_beard(face, cat, photo, model: HairWords) -> dict:
    """Beard colour word -> probability (face: catalogue_match.photo_frame; photo: photo_vector); with the model's maps
    and renders a lookcolour.WordProbs carrying this photo's beard colour (its beard pixels' median) mapped."""
    f = beard_features(face, cat, photo)
    return model.colour_probs('beard', _call_any_size(model.detectors['beard_colour'], f)[1], stats_lab(f))


# ---- the words against the rest of the face (look 8) -----------------------------------------------------------------
GREY_WORDS = ('gray', 'white', 'mixed_gray')
GREY_SURE = 0.5                   # grey hair (or a beard) on a face that does not read old: at least this much
                                  # probability (all other colours together); an old face keeps the likeliest word
RED_BEARD = 0.9                   # under a cap: a beard at least this surely red ...
UNSURE_HAIR = 0.5                 # ... gives its red to hair whose likeliest word stays under this


def _same_kind(proba, new: dict):
    """`new` with proba's photo colour and renders when it carries them (lookcolour.WordProbs)."""
    from .lookcolour import WordProbs
    return WordProbs(new, proba.target, proba.renders) if isinstance(proba, WordProbs) else new


def grey_needs_age(proba, overall_age: str):
    """Colour word probabilities with the grey words dropped (the rest renormalised) when the likeliest word is grey,
    the face does not read old (ageskin's overall_age 'young' / 'middle') and grey has under GREY_SURE: the other
    colours together are likelier, only split over their shades. Else proba itself (None and no age too). Chosen on
    CelebA training + validation men (evidence\\v2-look8-haircolour)."""
    if not proba or overall_age not in ('young', 'middle') or max(proba, key=proba.get) not in GREY_WORDS:
        return proba
    rest = {w: p for w, p in proba.items() if w not in GREY_WORDS}
    total = sum(rest.values())
    if sum(proba.values()) - total >= GREY_SURE or total <= 0:
        return proba
    return _same_kind(proba, {w: p / total for w, p in rest.items()})


def hair_of_red_beard(hair, beard):
    """The colour words of hair read below a brim: red alone when the beard is surely red (RED_BEARD) and the hair is
    unsure (UNSURE_HAIR), else hair itself. Red only: on the labelled training + validation headshots no other beard
    colour says more about the hair than the hair's own sliver does (evidence\\v2-look8-haircolour)."""
    if not hair or not beard or beard.get('red', 0.0) < RED_BEARD or max(hair.values()) >= UNSURE_HAIR:
        return hair
    return _same_kind(hair, {'red': beard['red']})


def stats_lab(f):
    """The median CIELAB (L50, a50, b50) of the first colour_stats block of a feature vector, or None (no pixels)."""
    i = [STAT_NAMES.index(n) for n in ('n', 'L50', 'a50', 'b50')]
    return None if f[i[0]] <= 0 else np.array([f[i[1]], f[i[2]], f[i[3]]], float)
