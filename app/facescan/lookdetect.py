"""Facial hair, beard length, freckles and brow thickness read from the photo by small learned detectors (Task T2).

The game's own labels cannot teach these (sculpted-head players carry none), so the detectors were trained on our own
visual labels of 998 official headshots (evidence\\v2-vlabels; tools\\train_lookdetect.py -> data\\lookdetect.npz,
gitignored). Features come from the same tracker points and face frame match uses (catalogue_match.photo_frame), so
training and use agree:
- facial hair (family and length): darkness against the face's own skin, local texture and colour in the lower face,
  pooled on a grid (left and right sides averaged) and per zone, and how much each family's best catalogue option
  lowers the error against the clean head (catalogue_match.facial_hair_scores);
- brows: darkness and texture of the brow band on a grid, how tall the band of hair is, forehead shade (cap), and
  every catalogue brow's fit;
- freckles: shares of small dark spots on the cheeks and the nose at a fixed face size (several spot sizes and
  contrasts), the spots' colour, the skin, and how dark the lower face is (a beard over the cheeks).
Each detector is a standardised linear (softmax) or one-hidden-layer model, run in numpy.

Mapping to the game (choices in styles.match_looks / safe_looks, catalogue_match, lookcolour):
- facial hair: FH_FAMILY puts every catalogue style in one of the same seven families (from the renders,
  evidence\\v2-vlabels\\scripts\\fh_components.py + gamelabels.py rules); clean -> no layer;
- length: stubble / short / long -> Stubble / Medium / Full (GAME_LENGTH);
- brows: BROW_CLASS puts the 18 male brows in thin / medium / thick by rendered band height;
- freckles: none -> pattern 0, amount 0; few / many -> the pattern and amount stored at training (freckle_map), the
  catalogue render nearest in spot density.
"""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import skin

DATA = Path(__file__).resolve().parent / 'data'
MODEL = DATA / 'lookdetect.npz'

FAMILIES = ('clean', 'stubble', 'moustache', 'chin', 'moustache_chin', 'short_beard', 'long_beard')
LENGTHS = ('stubble', 'short', 'long')
FRECKLES = ('none', 'few', 'many')
BROWS = ('thin', 'medium', 'thick')
DETECTORS = {'facial_hair': ('facial_hair', FAMILIES), 'length': ('facial_hair', LENGTHS),
             'freckles': ('freckles', FRECKLES), 'brows': ('brows', BROWS)}   # name: (feature set, classes)
GAME_LENGTH = {'stubble': 0, 'short': 1, 'long': 2}

# Every catalogue facial hair style (1..109) by family, from its render (the longest render where the style has
# lengths): which face parts it darkens against the clean-shaven render (evidence\v2-vlabels\scripts\fh_components.tsv:
# M upper lip, C chin, J beside the mouth / along the jaw, L under the chin) by the rules the labels' game words use
# (gamelabels.py): the stubble styles 73, 93, 52, 40 and the other styles that darken no part (92, 104) -> stubble;
# J -> short_beard, or long_beard for a strand beard (no length) that hangs under the chin; M + C -> moustache_chin;
# M -> moustache; C (or a line under the chin) -> chin. One change for picking (the guide's short beard runs "along
# the jaw line from near the ears down to the chin"): J that never reaches the chin (no C, no L) is no beard: with M
# (the handlebars 7, 8, 48, 68, 74) -> moustache; alone (the mutton chops 67 Hulihee, 101 Lasouvarov) -> 'other',
# never chosen: no player of the roster wears either (FH_ROSTER 0 / 0 of 2,016), and with them in short_beard the
# within-family score without the roster prior picks them for 3 of 69 train + validation game layers (none with the
# prior; evidence\v2-lookdetect\infamily_choose.py, test players not used).
_FAMILY_STYLES = {
    'stubble': (40, 52, 73, 92, 93, 104),
    'moustache': (3, 4, 5, 6, 7, 8, 22, 29, 30, 31, 48, 49, 63, 68, 74, 88, 89, 90, 91),
    'chin': (1, 2, 9, 11, 13, 15, 16, 21, 33, 35, 37, 50, 61, 62, 66, 69, 70, 72, 75, 76, 77, 78, 79, 80, 81, 82, 83,
             84, 85, 86, 87, 94, 95, 96, 97, 102, 105, 106, 107, 108, 109),
    'moustache_chin': (12, 14, 17, 18, 19, 20, 23, 32, 42, 54),
    'short_beard': (10, 24, 25, 26, 27, 28, 34, 36, 41, 44, 46, 51, 55, 98, 99, 100, 103),
    'long_beard': (38, 39, 43, 45, 47, 53, 56, 57, 58, 59, 60, 64, 65, 71),
    'other': (67, 101),
}
FH_FAMILY = {s: f for f, styles in _FAMILY_STYLES.items() for s in styles}

# The 18 male brows by rendered hair area (catalogue_match.brow_area: per column, the darkness a catalogue brow adds
# over the browless head summed over the rows where it adds hair, i.e. darkness x height), in three natural classes
# (catalogue_match.brow_classes, least spread inside the classes): Wispy 1.11, Thin Curvy 1.38, Thin Long 1.54 |
# Normal C 1.88, Very Thin 2.07, Normal A 2.12, Medium Long 2.16, Curvy Long 2.18, Normal B 2.24, Monobrow 2.33,
# Bushy Straight 2.39, Curvy Short 2.44, Bushy Short 2.52 | Short Straight 3.01, Bushy Curvy 3.12, Bushy Spikes 3.52,
# Bushy 3.80. Bushy Short and Bushy Straight render like the medium brows (2.52 / 2.39 against 3.01 for the thinnest
# thick one), so they stay medium. None (17) draws no brow: thin, but never chosen.
BROW_CLASS = {10: 'thin', 3: 'thin', 11: 'thin', 17: 'thin',
              0: 'medium', 2: 'medium', 12: 'medium', 1: 'medium', 14: 'medium', 15: 'medium', 7: 'medium',
              13: 'medium', 8: 'medium', 16: 'medium',
              9: 'thick', 5: 'thick', 6: 'thick', 4: 'thick'}

# ---- features ----------------------------------------------------------------------------------------------------------

FH_ROWS = (120, 288)             # lower face rows of the facial hair frame (the nose tip is at row ~150)
GRID = 24                        # grid cell, frame px
TEXTURE_SIGMA = 2.0              # local texture: |L* - L* blurred by this many frame px|
FH_ZONES = ('moustache', 'chin', 'jaw', 'past_jaw', 'smile')
BROW_ROWS = (40, 112)
BROW_GRID = (8, 16)              # rows, columns of a brow cell
FOREHEAD_ROWS = (20, 50)
FRECKLE_SIZES = (128.0, 256.0)   # face sizes (px between the eyes' outer corners) the spots are counted at
SPOT_BLURS = ((0.7, 1.5), (1.0, 2.5), (1.5, 4.0))    # (fine, wide) Gaussian blur pairs, canvas px at 128
SPOT_DARK = (0.02, 0.03, 0.05, 0.08)                 # relative darkness of a spot against its surroundings


def _pool(values, weight, rows, cols, cell_h, cell_w, mirror=True) -> np.ndarray:
    """Weighted means over a grid of cells (rows / cols are (start, stop) of the frame); a cell nobody sees gets the
    weighted mean of the whole area. mirror: the left and right halves averaged (columns folded about the middle)."""
    v = values[rows[0]:rows[1], cols[0]:cols[1]]
    w = weight[rows[0]:rows[1], cols[0]:cols[1]]
    if mirror:
        v, w = (v + v[:, ::-1]) / 2, (w + w[:, ::-1]) / 2
        v = v[:, :v.shape[1] // 2]
        w = w[:, :w.shape[1] // 2]
    h, wd = v.shape[0] // cell_h, v.shape[1] // cell_w
    v = v[:h * cell_h, :wd * cell_w].reshape(h, cell_h, wd, cell_w)
    w = w[:h * cell_h, :wd * cell_w].reshape(h, cell_h, wd, cell_w)
    s = w.sum((1, 3))
    overall = float((v * w).sum() / max(float(w.sum()), 1e-9))
    return np.where(s > 1e-6, (v * w).sum((1, 3)) / np.maximum(s, 1e-9), overall).ravel()


def _wmean(values, weight) -> float:
    return float((values * weight).sum() / max(float(weight.sum()), 1e-9))


def _wquant(values, weight, q) -> float:
    sel = weight > 0.5
    return float(np.quantile(values[sel], q)) if sel.sum() >= 5 else 0.0


def _texture(lab):
    import cv2
    L = np.ascontiguousarray(lab[..., 0], np.float32)
    return np.abs(L - cv2.GaussianBlur(L, (0, 0), TEXTURE_SIGMA))


def facial_hair_features(face, cat) -> np.ndarray:
    """The lower face (see the module notes); face: catalogue_match.photo_frame of the photo."""
    from . import catalogue_match as cm
    lab = skin._lab(face.fh_rgb)
    sk = skin._lab(face.skin)
    tex = _texture(lab)
    d, w = face.fh_dark, face.fh_weight
    cols = (0, cm.FRAME)
    f = [_pool(d, w, FH_ROWS, cols, GRID, GRID), _pool(tex, w, FH_ROWS, cols, GRID, GRID)]
    z = cat.zones
    zs = []
    for name in FH_ZONES:
        wz = w * z[name]
        zs += [_wmean(d, wz), _wquant(d, wz, 0.75), _wquant(d, wz, 0.9), _wmean(tex, wz),
               _wmean(lab[..., 1] - sk[1], wz), _wmean(lab[..., 2] - sk[2], wz)]
    E, e0, past = cm.facial_hair_scores(face, cat)
    fam = [FH_FAMILY.get(int(s), 'clean') for s, _ in cat.fh_keys]
    gains = []
    for name in FAMILIES[1:]:
        idx = [i for i, x in enumerate(fam) if x == name]
        gains.append((e0 - float(E[idx].min())) / max(e0, 1e-9) if idx else 0.0)
    f.append(np.array(zs + gains + [past, np.log(max(e0, 1e-9)), *sk, face.smile]))
    return np.concatenate(f).astype(np.float64)


def brow_features(face, cat) -> np.ndarray:
    """The brow band (see the module notes)."""
    from . import catalogue_match as cm
    lab = skin._lab(face.brow_rgb)
    sk = skin._lab(face.skin)
    tex = _texture(lab)
    d, w = face.brow_dark, face.brow_weight
    cols = (16, cm.FRAME - 16)
    f = [_pool(d, w, BROW_ROWS, cols, *BROW_GRID), _pool(tex, w, BROW_ROWS, cols, *BROW_GRID)]
    R0 = cm._hairness(cat.brow_base, cm.BROW_RAMP)
    added = cm._hairness(d, cm.BROW_RAMP) - R0
    band = slice(*cm.BROW_BAND)
    seen = w[band] > 0.5
    heights = []
    for t in (0.2, cm.BROW_HAIR, 0.5):
        cnt = ((added[band] > t) & seen).sum(0)
        used = cnt >= 2
        heights += [float(cnt[used].mean()) if used.any() else 0.0, float(used.mean())]
    wb = w * cat.zones['brow']
    fore = np.zeros_like(w)
    fore[slice(*FOREHEAD_ROWS), 32:cm.FRAME - 32] = 1.0
    bl = lab[band][seen] if seen.any() else lab.reshape(-1, 3)
    extra = heights + [_wquant(d, wb, 0.95), _wmean(d, wb), _wmean(d, w * fore), _wmean(tex, w * fore),
                       float(np.quantile(bl[:, 0], 0.1)), *sk]
    choice = cm.choose_brow(face, cat)
    score = np.zeros(len(cat.brow_keys))
    for (v,), s in choice.ranking:
        score[list(cat.brow_keys).index(v)] = s
    photo_thick = _wmean((added > cm.BROW_HAIR).astype(float), wb)
    f.append(np.array(extra + list(score - score.min()) + [photo_thick]))
    return np.concatenate(f).astype(np.float64)


def _spot_canvas(rgb, points, size_d):
    """(L*, a*, b* canvas, cheek mask, nose mask): the picture upright with the eyes' outer corners size_d px apart
    (area resampling), as lookcolour.freckle_share lays it."""
    import cv2
    from .lookcolour import FRECKLE_NOSE
    from .styles import EYE_OUTER
    rgb = np.asarray(rgb)
    points = np.asarray(points, float)
    a, b = points[EYE_OUTER[0], :2], points[EYE_OUTER[1], :2]
    v = b - a
    k = size_d / max(float(np.hypot(*v)), 1e-6)
    ang = -np.arctan2(v[1], v[0])
    r = k * np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    size = int(3 * size_d)
    m = np.hstack([r, (np.array([size / 2, 1.2 * size_d]) - r @ ((a + b) / 2))[:, None]])
    img = cv2.warpAffine(np.ascontiguousarray(rgb, np.uint8), m, (size, size), flags=cv2.INTER_AREA,
                         borderMode=cv2.BORDER_REPLICATE)
    q = points[:, :2] @ m[:, :2].T + m[:, 2]
    cheeks = np.zeros((size, size), np.uint8)
    for poly in skin.CHEEK_POLYGONS:
        cv2.fillPoly(cheeks, [np.round(q[list(poly)] * 4).astype(np.int32)], 1, shift=2)
    nose = np.zeros((size, size), np.uint8)
    cv2.fillPoly(nose, [cv2.convexHull(np.round(q[list(FRECKLE_NOSE)] * 4).astype(np.int32))], 1, shift=2)
    return skin._lab(img.astype(float) / 255.0).astype(np.float32), cheeks.astype(bool), nose.astype(bool)


def freckle_features(rgb, points, face, cat) -> np.ndarray:
    """Spots on the cheeks and nose (see the module notes)."""
    import cv2
    out = []
    colour = [0.0, 0.0]
    hp = []
    for size_d in FRECKLE_SIZES:
        lab, cheeks, nose = _spot_canvas(rgb, points, size_d)
        L = lab[..., 0]
        k = size_d / FRECKLE_SIZES[0]
        for fine_s, wide_s in SPOT_BLURS:
            fine = cv2.GaussianBlur(L, (0, 0), fine_s * k)
            wide = cv2.GaussianBlur(L, (0, 0), wide_s * k)
            rel = (wide - fine) / np.maximum(wide, 1.0)
            for t in SPOT_DARK:
                spots = rel > t
                out += [float(spots[cheeks].mean()) if cheeks.any() else 0.0,
                        float(spots[nose].mean()) if nose.any() else 0.0]
            if size_d == FRECKLE_SIZES[-1] and (fine_s, wide_s) == SPOT_BLURS[0]:
                spots = (rel > SPOT_DARK[1]) & (cheeks | nose)
                if spots.any():
                    for c in (1, 2):
                        ch = lab[..., c]
                        colour[c - 1] = float((cv2.GaussianBlur(ch, (0, 0), wide_s * k)[spots]
                                               - cv2.GaussianBlur(ch, (0, 0), fine_s * k)[spots]).mean())
        both = cheeks | nose
        hp.append(float(np.std((L - cv2.GaussianBlur(L, (0, 0), 2.0 * k))[both])) if both.any() else 0.0)
    w = face.fh_weight
    z = cat.zones
    lower = [_wmean(face.fh_dark, w * z[n]) for n in ('jaw', 'moustache', 'chin')]
    return np.array(out + colour + hp + lower + list(skin._lab(face.skin))).astype(np.float64)


def features(rgb, points, face, cat) -> dict:
    """{feature set: (K,) vector} for the detectors (DETECTORS)."""
    return {'facial_hair': facial_hair_features(face, cat), 'brows': brow_features(face, cat),
            'freckles': freckle_features(rgb, points, face, cat)}


_CONSTANT_TYPES = (int, float, str, bool, tuple, list, dict, set, frozenset, type(None))


def _code_names(code) -> set:
    """Every global / attribute / imported name a code object (and the code nested in it) uses."""
    names = set(code.co_names)
    for c in code.co_consts:
        if hasattr(c, 'co_names'):
            names |= _code_names(c)
    return names


def _feature_parts() -> dict:
    """{'module.name': source or repr}: the feature code (features() and every facescan function, class and constant it
    reaches, however deep: names resolved in the function's own module and in the facescan modules it names, lazy
    imports included), for feature_fingerprint. Roots: features() and what makes its inputs, the photo's face frame
    (catalogue_match.photo_frame) and the catalogue it is read against (catalogue_match.load_catalogue)."""
    import importlib
    import importlib.util
    import inspect
    import sys
    import types
    from . import catalogue_match as cm
    parts, todo, seen = {}, [features, cm.photo_frame, cm.load_catalogue], set()
    for f in todo:
        parts[f'{f.__module__}.{f.__name__}'] = inspect.getsource(f)
    while todo:
        f = todo.pop()
        if id(f) in seen:
            continue
        seen.add(id(f))
        names = _code_names(f.__code__)
        own = sys.modules[f.__module__]
        mods, modnames = [own], set()
        for n in names:
            v = f.__globals__.get(n)
            if isinstance(v, types.ModuleType):
                modnames.add(n)
                if v.__name__.startswith('facescan'):
                    mods.append(v)
            elif n.isidentifier() and not n.startswith('_') and importlib.util.find_spec(f'facescan.{n}'):
                modnames.add(n)                     # a lazy `from . import n` / `from .n import x`
                mods.append(importlib.import_module(f'facescan.{n}'))
        for n in sorted(names - modnames):
            for m in mods:
                if n not in vars(m):
                    continue
                v = vars(m)[n]
                v = getattr(v, '__wrapped__', v) if callable(v) else v      # lru_cache'd functions
                key = f'{m.__name__}.{n}'
                if isinstance(v, types.FunctionType) and v.__module__.startswith('facescan'):
                    parts[key] = inspect.getsource(v)
                    todo.append(v)
                elif isinstance(v, type) and v.__module__.startswith('facescan'):
                    parts[key] = inspect.getsource(v)
                elif isinstance(v, _CONSTANT_TYPES):
                    parts[key] = repr(v)
    return parts


_cat_hash = {}


def _catalogue_digest(path) -> str:
    """SHA-256 of the catalogue's arrays (name, dtype, shape, bytes, in name order), not of the file: savez_compressed
    stamps the time into the zip, so the same catalogue saved again must not make the model stale."""
    import hashlib
    path = Path(path)
    if not path.is_file():
        return 'missing'
    st = path.stat()
    key = (str(path), st.st_size, st.st_mtime_ns)
    if key not in _cat_hash:
        h = hashlib.sha256()
        with np.load(path, allow_pickle=False) as z:
            for name in sorted(z.files):
                a = np.ascontiguousarray(z[name])
                h.update(f'{name} {a.dtype.str} {a.shape}'.encode() + b'\0' + a.tobytes() + b'\0')
        _cat_hash[key] = h.hexdigest()
    return _cat_hash[key]


def feature_fingerprint() -> str:
    """16 hex digits: SHA-256 over the feature code (_feature_parts: every function, class and constant the features
    reach) and the catalogue's arrays (catalogue_match.CATALOGUE). A model trained on other features is refused, so a
    change to the feature code or the catalogue can never be used with a stale model."""
    import hashlib
    from . import catalogue_match as cm
    h = hashlib.sha256()
    for key, text in sorted(_feature_parts().items()):
        h.update(key.encode() + b'\0' + text.encode() + b'\0')
    h.update(_catalogue_digest(cm.CATALOGUE).encode())
    return h.hexdigest()[:16]


# ---- the detectors -----------------------------------------------------------------------------------------------------

@dataclass
class Detector:
    """A small classifier: (x - mu) / sd, then dense layers (ReLU between), softmax over `classes`. margin
    (class, threshold), chosen on validation: that class is called whenever its probability reaches the threshold
    (Task T2 fix: lean clean / no freckles when in doubt)."""
    classes: tuple
    mu: np.ndarray
    sd: np.ndarray
    layers: list                 # [(W (in, out), b (out,))]
    margin: tuple = None

    def proba(self, x) -> np.ndarray:
        h = (np.atleast_2d(np.asarray(x, float)) - self.mu) / self.sd
        for i, (W, b) in enumerate(self.layers):
            h = h @ W + b
            if i < len(self.layers) - 1:
                h = np.maximum(h, 0.0)
        h = h - h.max(1, keepdims=True)
        e = np.exp(h)
        return e / e.sum(1, keepdims=True)

    def call(self, x) -> tuple:
        """(class, probabilities (n_classes,)) of one feature vector."""
        p = self.proba(x)[0]
        if self.margin is not None and p[self.classes.index(self.margin[0])] >= self.margin[1]:
            return self.margin[0], p
        return self.classes[int(np.argmax(p))], p

    def to_arrays(self, name: str) -> dict:
        out = {f'{name}_classes': np.array(self.classes), f'{name}_mu': self.mu, f'{name}_sd': self.sd,
               f'{name}_nlayers': np.int64(len(self.layers))}
        for i, (W, b) in enumerate(self.layers):
            out[f'{name}_W{i}'], out[f'{name}_b{i}'] = np.asarray(W, float), np.asarray(b, float)
        if self.margin is not None:
            out[f'{name}_margin_class'], out[f'{name}_margin'] = np.array(self.margin[0]), np.float64(self.margin[1])
        return out

    @classmethod
    def from_arrays(cls, z, name: str) -> 'Detector':
        n = int(z[f'{name}_nlayers'])
        margin = ((str(z[f'{name}_margin_class']), float(z[f'{name}_margin']))
                  if f'{name}_margin' in getattr(z, 'files', z) else None)
        return cls(tuple(str(c) for c in z[f'{name}_classes']), np.asarray(z[f'{name}_mu'], float),
                   np.asarray(z[f'{name}_sd'], float),
                   [(np.asarray(z[f'{name}_W{i}'], float), np.asarray(z[f'{name}_b{i}'], float)) for i in range(n)],
                   margin)


@dataclass
class LookDetectors:
    detectors: dict              # name -> Detector (DETECTORS)
    freckle_map: dict            # 'few' / 'many' -> (pattern 1..3, amount 0..100)
    notes: dict = field(default_factory=dict)
    clean: Detector = None       # Task T6: clean vs facial hair ('clean', 'facial_hair'), with its own margin; None: T2's

    def to_arrays(self) -> dict:
        out = {'features_hash': np.array(feature_fingerprint()),
               'freckle_map': np.array([self.freckle_map[c] for c in FRECKLES[1:]], np.int64)}
        for name, det in self.detectors.items():
            out.update(det.to_arrays(name))
        if self.clean is not None:
            out.update(self.clean.to_arrays('clean'))
        return out

    @classmethod
    def from_arrays(cls, z) -> 'LookDetectors':
        files = getattr(z, 'files', z)
        if 'features_hash' not in files or str(z['features_hash']) != feature_fingerprint():
            raise FileNotFoundError(f'{MODEL} was made for other features: run tools\\train_lookdetect.py again')
        fm = np.asarray(z['freckle_map'], int)
        return cls({name: Detector.from_arrays(z, name) for name in DETECTORS},
                   {c: (int(fm[i, 0]), int(fm[i, 1])) for i, c in enumerate(FRECKLES[1:])},
                   clean=Detector.from_arrays(z, 'clean') if 'clean_classes' in files else None)


_loaded = {}


def load_detectors(path: Path = None) -> LookDetectors:
    """The trained detectors (MODEL by default; cached while the file is unchanged). FileNotFoundError if missing."""
    path = Path(MODEL if path is None else path)
    if not path.is_file():
        raise FileNotFoundError(f'{path} is missing: run tools\\train_lookdetect.py')
    st = path.stat()
    key = (str(path.resolve()), st.st_size, st.st_mtime_ns)
    if key not in _loaded:
        with np.load(path, allow_pickle=False) as z:
            _loaded[key] = LookDetectors.from_arrays({k: z[k] for k in z.files})
    return _loaded[key]


@dataclass
class LookCalls:
    """What the detectors read from a photo (each with its probabilities)."""
    facial_hair: str
    length: str
    freckles: str
    brows: str
    proba: dict

    def p(self, name: str) -> float:
        """The probability of the class called (which a margin may have called over a likelier one)."""
        det = {'facial_hair': FAMILIES, 'length': LENGTHS, 'freckles': FRECKLES, 'brows': BROWS}[name]
        return float(self.proba[name][det.index(getattr(self, name))])

    def note(self, name: str) -> str:
        """'<class called> (p=<its probability>)' (look check 4: the decision first, its probability beside it)."""
        return f'{getattr(self, name)} (p={self.p(name):.2f})'


def facial_hair_call(dets: LookDetectors, x) -> tuple:
    """(family, probabilities over FAMILIES) of facial-hair features x: T2's detector alone, or (Task T6) the clean-vs-not
    detector first (clean when its own margin or argmax says so) and T2's likeliest beard family otherwise; the
    probabilities are then P(clean) and (1 - P(clean)) times T2's beard families renormalised."""
    call, p = dets.detectors['facial_hair'].call(x)
    if dets.clean is None:
        return call, p
    c, pc = dets.clean.call(x)
    clean = float(pc[list(dets.clean.classes).index('clean')])
    beard = np.asarray(p, float)[1:]
    beard = beard / beard.sum() if beard.sum() > 0 else np.full(len(beard), 1.0 / len(beard))
    proba = np.concatenate([[clean], (1.0 - clean) * beard])
    return ('clean' if c == 'clean' else FAMILIES[1 + int(np.argmax(beard))]), proba


def detect(rgb, points, face, cat, dets: LookDetectors) -> LookCalls:
    """Run every detector on the photo (face: catalogue_match.photo_frame of it); facial hair by facial_hair_call."""
    feats = features(rgb, points, face, cat)
    calls, proba = {}, {}
    for name, (fset, _) in DETECTORS.items():
        calls[name], proba[name] = dets.detectors[name].call(feats[fset])
    calls['facial_hair'], proba['facial_hair'] = facial_hair_call(dets, feats['facial_hair'])
    return LookCalls(calls['facial_hair'], calls['length'], calls['freckles'], calls['brows'], proba)


def freckle_values(call: str, dets: LookDetectors) -> tuple:
    """(pattern, amount) written for a freckle call: none -> (0, 0)."""
    return (0, 0) if call == 'none' else dets.freckle_map[call]
