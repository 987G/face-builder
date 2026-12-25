"""Eye colour read from a photo's irises in the words our labellers used (Face Scan v2, Task T9).

Today's eye colour (lookcolour.pick_eye over skin's look model) was learned from the game's own labels of its generic
players; it read Judge's brown eyes as Eye Color 3 and a green-eyed man as dark brown. We labelled the eyes of real
photos by eye (evidence\\v2-vlabels8: MLB headshots, Commons photos, CelebA-HQ) with six words, and the game's 16 eye
colours with the same words (3 labellers each, GAME_WORDS). tools\\train_eyecolour.py learns a small classifier from
the numbers below to the words (facescan\\data\\eye_words.npz, gitignored). The written value is the word's game eye
(WORD_VALUES: the labellers' renders for the word, except brown, which writes dark brown's: WRITE_RULINGS);
where several game eyes carry the word (hazel, green, blue), the one whose render is nearest this photo's iris colour
after a photo -> render map (per channel a line, fitted so each word's typical photo lands on its renders).

The numbers (iris_read), from the same eye points match uses (facescan.landmarks: the iris centres 468 / 473 with
their 4 edge points and the eye-opening contours):
- the iris ring (RING of the iris radius: no pupil, no rim) inside the eye opening narrowed by LID_SHRINK across the
  eye (no lids, no lashes), highlights (luma HIGHLIGHT and up) and the darkest / brightest RING_TRIM left out;
- the white of the eye beside the iris (SCLERA_FROM radii out, its brighter half): the photo's own white. The ring
  is read raw and balanced (each channel in linear light divided by the white's: the photo as if the white of the
  eye were white), so a warm or blue cast and the exposure fall out;
- the cheek skin (skin.photo_skin), the photo's second reference of its light.
Every feature is computed by the same code at training time and in match.
"""
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from . import skin

MODEL = Path(__file__).resolve().parent / 'data' / 'eye_words.npz'
WORDS = ('brown_dark', 'brown', 'hazel', 'green', 'blue', 'gray')
MERGED = {'brown_dark': 'brown', 'brown': 'brown', 'hazel': 'green_hazel', 'green': 'green_hazel',
          'blue': 'blue_gray', 'gray': 'blue_gray'}
# The game's eye colour (stored 0..15 = editor "Eye Color 1".."16", lookcolour.EYE_BITS) -> the word 2 or 3 of the 3
# labellers gave its render (evidence\\v2-vlabels8 answers_A/B/C; tools\\train_eyecolour.py checks this table). What
# each render looks like: today's picker is scored in these words, and the photo -> render map pairs a word's photos
# with these renders (LABELLED_VALUES).
GAME_WORDS = ('hazel', 'hazel', 'brown', 'brown_dark', 'gray', 'blue', 'blue', 'blue',
              'green', 'hazel', 'green', 'green', 'green', 'green', 'green', 'hazel')
LABELLED_VALUES = {w: tuple(v for v, g in enumerate(GAME_WORDS) if g == w) for w in WORDS}
# The eyes a word WRITES: brown writes 3 (Eye Color 4), like brown_dark. Render 2 (Eye Color 3), the labellers' brown
# (2 of 3), is olive and looks hazel in game; a brown-eyed man should look brown, even if lighter brown eyes come out a
# shade dark. So eye 2 is never written.
WRITE_RULINGS = {'brown': (3,)}
WORD_VALUES = {w: WRITE_RULINGS.get(w, LABELLED_VALUES[w]) for w in WORDS}
DEFAULT_WORD = 'brown_dark'       # no iris readable: lookcolour.DEFAULT_EYE (3) is this word's one game eye

# (iris centre, eye-opening contour starting at the outer corner, the inner corner 8 points on) per eye
IRIS_EYES = ((468, (33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246)),
             (473, (263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466)))
RING = (0.35, 0.85)               # the iris ring, in iris radii from the centre
INNER_OUTER = 0.6                 # inner ring / outer ring split (a hazel iris differs from centre to rim)
SCLERA_FROM = 1.15                # the white of the eye: this many iris radii out, inside the eye opening
LID_SHRINK = 0.8                  # the eye opening narrowed across the eye to this share (no lid edge or lash)
HIGHLIGHT = 230                   # luma (0..255) from which a pixel is a highlight
RING_TRIM = (0.10, 0.95)          # ring pixels kept between these luma quantiles (lash shadow; a highlight's halo)
MIN_RING_SHARE = 0.15             # an eye counts when this share of its ring shows
MIN_SCLERA_PX = 8
LUMA = (0.2126, 0.7152, 0.0722)  # Rec. 709 luma weights (a tuple: part of the feature fingerprint)
STAT_NAMES = ('L50', 'a50', 'b50', 'L_light', 'a_light', 'b_light')
FEATURE_NAMES = (tuple(f'raw_{n}' for n in STAT_NAMES) + tuple(f'bal_{n}' for n in STAT_NAMES)
                 + ('bal_da_inner', 'bal_db_inner', 'bal_sd_a', 'bal_sd_b', 'bal_share_blue', 'bal_share_green',
                    'sclera_L', 'sclera_a', 'sclera_b', 'skin_L', 'skin_a', 'skin_b', 'log_ring_px'))


def merged(word: str) -> str:
    return MERGED[word]


@dataclass
class IrisRead:
    features: np.ndarray          # (len(FEATURE_NAMES),)
    colour: np.ndarray            # (3,) CIELAB: the balanced ring's median (the photo -> render map's input)


def _stats(lab) -> np.ndarray:
    """Median L*, a*, b* and the median of the lighter quarter (where a dark iris shows its colour)."""
    light = lab[lab[:, 0] >= np.quantile(lab[:, 0], 0.75)]
    return np.concatenate([np.median(lab, 0), np.median(light, 0)])


def _eye_pixels(rgb, points, centre, contour):
    """(ring pixels (N, 3) 0..255, their radius share (N,), sclera pixels (M, 3)) of one eye, or None."""
    p = np.asarray(points, float)[:, :2]
    c = p[centre]
    r = float(np.linalg.norm(p[centre + 1:centre + 5] - c, axis=1).mean())
    poly = p[list(contour)]
    if not np.isfinite(r) or r < 1.0 or not np.all(np.isfinite(poly)):
        return None
    u = poly[8] - poly[0]
    if np.linalg.norm(u) < 1e-6:
        return None
    u /= np.linalg.norm(u)
    mid = poly.mean(0)
    d = poly - mid
    along = d @ u
    poly = mid + along[:, None] * u + LID_SHRINK * (d - along[:, None] * u)
    h, w = rgb.shape[:2]
    lo = np.floor(np.minimum(poly.min(0), c - r)).astype(int)
    hi = np.ceil(np.maximum(poly.max(0), c + r)).astype(int) + 1
    x0, y0 = max(lo[0], 0), max(lo[1], 0)
    x1, y1 = min(hi[0], w), min(hi[1], h)
    if x0 >= x1 or y0 >= y1:
        return None
    yy, xx = np.mgrid[y0:y1, x0:x1] + 0.5
    inside = skin._in_polygon(xx, yy, poly)
    rho = np.hypot(xx - c[0], yy - c[1]) / r
    ring = inside & (rho >= RING[0]) & (rho <= RING[1])
    full = np.pi * (RING[1] ** 2 - RING[0] ** 2) * r * r
    if ring.sum() < MIN_RING_SHARE * full:
        return None
    px = rgb[y0:y1, x0:x1].astype(float)
    return px[ring], rho[ring], px[inside & (rho >= SCLERA_FROM)]


def iris_read(rgb, points) -> Optional[IrisRead]:
    """The iris numbers (FEATURE_NAMES) of a photo (uint8 RGB, or float 0..1 read as the same bytes) with MediaPipe
    points in pixels: both eyes' rings pooled. None when no eye shows enough of its ring, the white of the eye or the
    cheeks cannot be read."""
    rgb = np.asarray(rgb)
    if not np.issubdtype(rgb.dtype, np.integer):
        rgb = np.round(np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    eyes = [e for e in (_eye_pixels(rgb, points, c, k) for c, k in IRIS_EYES) if e is not None]
    if not eyes:
        return None
    ring = np.concatenate([e[0] for e in eyes])
    rho = np.concatenate([e[1] for e in eyes])
    sclera = np.concatenate([e[2] for e in eyes])
    if len(sclera) < MIN_SCLERA_PX:
        return None
    try:
        skin_srgb = skin.photo_skin(rgb, points)
    except ValueError:
        return None
    lum = ring @ LUMA
    keep = lum < HIGHLIGHT
    if keep.sum() < 4:
        return None
    lo, hi = np.quantile(lum[keep], RING_TRIM)
    keep &= (lum >= lo) & (lum <= hi)
    ring, rho = ring[keep], rho[keep]
    if len(ring) < 4:
        return None
    sl = sclera @ LUMA
    white = np.median(sclera[sl >= np.median(sl)], 0) / 255.0
    raw = skin._lab(ring / 255.0)
    bal = skin._lab(skin.to_srgb(skin.to_linear(ring / 255.0) / np.maximum(skin.to_linear(white), 1e-3)))
    inner = rho < INNER_OUTER
    d_inner = (np.median(bal[inner, 1:], 0) - np.median(bal[~inner, 1:], 0) if inner.any() and (~inner).any()
               else np.zeros(2))
    feats = np.concatenate([_stats(raw), _stats(bal), d_inner, bal[:, 1:].std(0),
                            [np.mean(bal[:, 2] < 0), np.mean(bal[:, 1] < 0)], skin._lab(white), skin._lab(skin_srgb),
                            [np.log(len(ring))]])
    return IrisRead(feats.astype(float), np.median(bal, 0))


def feature_fingerprint() -> str:
    """16 hex digits over the feature code (everything iris_read reaches): a model made on other features is refused."""
    import hashlib
    from .hairwords import code_parts
    h = hashlib.sha256()
    for key, text in sorted(code_parts([iris_read]).items()):
        h.update(key.encode() + b'\0' + text.encode() + b'\0')
    return h.hexdigest()[:16]


# ---- the model ------------------------------------------------------------------------------------------------------

@dataclass
class EyeReading:
    value: int                    # the game's eye colour 0..15 ("Eye Color" value + 1)
    word: str
    probs: dict                   # word -> probability
    how: str                      # how the value was chosen within the word

    def note(self) -> str:
        top = sorted(self.probs.items(), key=lambda kv: -kv[1])
        others = ', '.join(f'{w} {p:.2f}' for w, p in top[1:3])
        return f'{self.word} (p={self.probs[self.word]:.2f}; {others}) -> Eye Color {self.value + 1}, {self.how}'


@dataclass
class EyeWords:
    """tools\\train_eyecolour.py's model (every choice made on training + validation people)."""
    detector: object              # lookdetect.Detector over FEATURE_NAMES -> WORDS
    render_lab: np.ndarray        # (16, 3) each game eye's render read as a photo (IrisRead.colour)
    photo_map: np.ndarray         # (3, 2) per CIELAB channel (slope, intercept): photo colour -> render colour
    notes: dict = field(default_factory=dict)

    def photo_render(self, colour) -> np.ndarray:
        m = np.asarray(self.photo_map, float)
        return m[:, 0] * np.asarray(colour, float) + m[:, 1]

    def value(self, word: str, colour) -> int:
        """The word's game eye; of several, the render nearest the photo's colour after photo_render."""
        cand = WORD_VALUES[word]
        if len(cand) == 1:
            return cand[0]
        t = self.photo_render(colour)
        return int(cand[int(np.argmin([np.linalg.norm(np.asarray(self.render_lab[v], float) - t) for v in cand]))])

    def read(self, rgb, points) -> Optional[EyeReading]:
        """The likeliest word and its game eye, or None when no iris can be read (iris_read)."""
        r = iris_read(rgb, points)
        if r is None:
            return None
        p = self.detector.proba(r.features)[0]
        probs = {str(w): float(q) for w, q in zip(self.detector.classes, p)}
        word = max(probs, key=probs.get)
        how = ('its one game eye' if len(WORD_VALUES[word]) == 1 else
               f'the nearest of its {len(WORD_VALUES[word])} renders')
        return EyeReading(self.value(word, r.colour), word, probs, how)

    def to_arrays(self) -> dict:
        out = {'features_hash': np.array(feature_fingerprint()), 'render_lab': np.asarray(self.render_lab, float),
               'photo_map': np.asarray(self.photo_map, float), 'notes': np.array(json.dumps(self.notes))}
        out.update(self.detector.to_arrays('eye'))
        return out

    @classmethod
    def from_arrays(cls, z) -> 'EyeWords':
        from .lookdetect import Detector
        files = getattr(z, 'files', z)
        if 'features_hash' not in files or str(z['features_hash']) != feature_fingerprint():
            raise FileNotFoundError(f'{MODEL} was made for other features: run tools\\train_eyecolour.py again')
        return cls(Detector.from_arrays(z, 'eye'), np.asarray(z['render_lab'], float),
                   np.asarray(z['photo_map'], float), json.loads(str(z['notes'])))


_loaded = {}


def load_model(path: Path = None) -> EyeWords:
    """The trained eye words (MODEL by default; cached while the file is unchanged). FileNotFoundError when missing or
    made for other features."""
    path = Path(MODEL if path is None else path)
    if not path.is_file():
        raise FileNotFoundError(f'{path} is missing: run tools\\train_eyecolour.py')
    st = path.stat()
    key = (str(path.resolve()), st.st_size, st.st_mtime_ns)
    if key not in _loaded:
        with np.load(path, allow_pickle=False) as z:
            _loaded[key] = EyeWords.from_arrays({k: z[k] for k in z.files})
    return _loaded[key]
