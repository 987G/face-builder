"""Locs, braids or twists hanging beside the face (look check 8): a yes / no the hair word model does not give (its texture
word is not read under a cap and leans to straight without one).

Two steps, both linear, learned on our own labels (evidence\\v2-look8-locs\\labels.tsv, tools\\train_locs.py ->
facescan\\data\\locs.npz):
1. features: beside the face, from the eyes down (region), the pixels the hair model calls hair and the clearly dark
   ones: how much, how low, colour, line strength at several widths, and the cheek skin. Under gate_p: no locs. It only
   spares nearly everybody step 2.
2. embed: the patch tokens of SHeaP's image network (sheap.MODEL, a ViT-B/16) after BLOCK blocks, averaged over those
   pixels; P(locs) >= min_p: locs. min_p is set so that nearly nobody without locs is called.
hang then says how low they reach, which picks the game style (hairdetect.LOCS_STYLES)."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import hairdetect as hd, skin

BLOCK = 8                         # transformer blocks run (chosen with the detector on training + validation people)
MODEL = Path(__file__).resolve().parent / 'data' / 'locs.npz'
FINE = 2                          # fine canvas pixels per hairdetect canvas pixel (80 between the eyes' outer corners)
LOW_U = 1.5                       # the region ends this far (eye-to-chin units) under the ear's bottom
HAIR_P = 0.3                      # hair: the hair model's probability at least this
DARK = 12.0                       # dark: this much under the cheek skin's and the background's L*
BLURS = (0.7, 1.4, 2.8, 5.6)      # fine canvas px
LINES = (1.0, 2.0, 3.0, 4.5)      # line widths (Gaussian sigma, fine px)
MIN_PX = 60                       # fine pixels: fewer say nothing about the texture
STATS = ('area', 'low', 'L50', 'L_spread', 'C50', 'band_1', 'band_2', 'band_3', 'line_1', 'line_2', 'line_3', 'line_4',
         'coherence_2', 'coherence_5', 'upright')
NAMES = tuple(f'{m}_{s}' for m in ('hair', 'dark') for s in STATS) + ('both_sides', 'skin_L', 'skin_a', 'skin_b')


def fine_canvas(rgb, points) -> np.ndarray:
    """(H * FINE, W * FINE, 3) uint8: the photo on the face canvas, FINE times finer."""
    import cv2
    return cv2.warpAffine(np.ascontiguousarray(rgb, np.uint8), hd.canvas_affine(points) * FINE,
                          (hd.CANVAS_W * FINE, hd.CANVAS_H * FINE), flags=cv2.INTER_AREA,
                          borderMode=cv2.BORDER_REPLICATE)


def region(q, seen, crown_u) -> np.ndarray:
    """(H, W) bool on the canvas: beside the face outline (never under the chin, where a beard is), from the eyes to
    LOW_U under the ear's bottom."""
    from .catalogue_match import SIDE_EAR_U
    eye_y, u, xa, xb, brow_y, crown_y = hd._frame(q, crown_u)
    out = hd._signed_distance(hd._polygon(q, hd.FACE_OVAL)) >= 1.0
    ox = np.asarray(q, float)[list(hd.FACE_OVAL), 0]
    half, mid = 0.45 * (ox.max() - ox.min()), 0.5 * (ox.max() + ox.min())
    out[:, hd._cols(mid - half, mid + half)] = False
    rows = np.zeros_like(out)
    rows[hd._rows(eye_y, eye_y + (SIDE_EAR_U + LOW_U) * u)] = True
    return out & rows & np.asarray(seen, bool)


def features(fine, hair_p, seen, q, skin_lab, crown_u) -> np.ndarray:
    """(len(NAMES),) of a fine canvas picture (uint8), the hair model's hair probability (H, W), the seen pixels, the
    canvas points and the cheek skin (CIELAB)."""
    import cv2
    eye_y, u, xa, xb, brow_y, crown_y = hd._frame(q, crown_u)
    lab = skin._lab(np.asarray(fine, np.float32) / 255.0).astype(np.float32)
    L = lab[..., 0]
    small = cv2.resize(lab, (hd.CANVAS_W, hd.CANVAS_H), interpolation=cv2.INTER_AREA)
    reg = region(q, seen, crown_u)
    bg = hd.background_lab(small, np.asarray(seen, bool))
    hair = reg & (hair_p >= HAIR_P)
    dark = reg & (small[..., 0] <= min(float(skin_lab[0]), float(bg[0])) - DARK)
    blurs = [cv2.GaussianBlur(L, (0, 0), s) for s in BLURS]
    bands = [np.abs(blurs[i] - blurs[i + 1]) for i in range(len(BLURS) - 1)]
    lines = []
    for s in LINES:
        g = cv2.GaussianBlur(L, (0, 0), s)
        xx, yy, xy = (cv2.Sobel(g, cv2.CV_32F, *o, ksize=3) for o in ((2, 0), (0, 2), (1, 1)))
        lines.append(s * s * (0.5 * np.abs(xx + yy) + np.sqrt(0.25 * (xx - yy) ** 2 + xy ** 2)) / 4)
    gx, gy = (cv2.Sobel(blurs[0], cv2.CV_32F, *o, ksize=3) for o in ((1, 0), (0, 1)))
    coh = []
    for s in (2.0, 5.0):
        jxx, jyy, jxy = (cv2.GaussianBlur(a, (0, 0), s) for a in (gx * gx, gy * gy, gx * gy))
        coh.append(np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / np.maximum(jxx + jyy, 1e-3))
    upright = (jxx - jyy) / np.maximum(jxx + jyy, 1e-3)
    out = []
    for m in (hair, dark):
        f = cv2.resize(m.astype(np.uint8), (hd.CANVAS_W * FINE, hd.CANVAS_H * FINE), interpolation=cv2.INTER_NEAREST) > 0
        yy = np.nonzero(m.any(1))[0]
        row = [np.log1p(m.sum() / (u * u) * 20), (float(yy.max()) - eye_y) / u if len(yy) else 0.0]
        if f.sum() < MIN_PX:
            out += row + [0.0] * (len(STATS) - 2)
            continue
        l10, l50, l90 = np.percentile(L[f], (10, 50, 90))
        row += [l50, l90 - l10, float(np.median(np.hypot(lab[..., 1], lab[..., 2])[f]))]
        row += [float(np.log1p(a[f].mean())) for a in (*bands, *lines)]
        row += [float(a[f].mean()) for a in (*coh, upright)]
        out += row
    left = hair[:, :int((xa + xb) / 2)].sum()
    right = hair.sum() - left
    return np.array(out + [float(min(left, right) / max(left, right, 1)), *np.asarray(skin_lab, float)[:3]], float)


def features_of(rgb, points, reading, crown_u) -> np.ndarray:
    """features of a photo and its hairdetect reading (read_hair)."""
    cv = reading.canvas
    return features(fine_canvas(rgb, points), reading.proba[..., hd.PIXEL_CLASSES.index('hair')], cv.seen, cv.q,
                    skin._lab(cv.skin), crown_u)


SQUARE = (0, 40, 160)             # the embedded square of the canvas: left, top, side (canvas px): brows to chest
SIDE = 224
PATCH = 16


def side_mask(rgb, cv, hair_p, skin_lab, crown_u) -> np.ndarray:
    """(H, W) bool on the canvas: the hair and clearly dark pixels beside the face (region)."""
    lab = skin._lab(cv.rgb.astype(float))
    bg = hd.background_lab(lab, cv.seen)
    dark = lab[..., 0] <= min(float(skin_lab[0]), float(bg[0])) - DARK
    return region(cv.q, cv.seen, crown_u) & ((hair_p >= HAIR_P) | dark)


def embed(rgb, points, mask, blocks) -> list:
    """Per block of `blocks`: (768,) the patch tokens of SHeaP's image network (sheap.MODEL, a ViT-B/16) after that many
    transformer blocks on the canvas square, averaged with the weights of `mask` (canvas) in each patch."""
    import cv2
    import torch
    from .sheap import _get_model
    x0, y0, n = SQUARE
    k = SIDE / n
    m = hd.canvas_affine(points) * k
    m[:, 2] -= (x0 * k, y0 * k)
    img = cv2.warpAffine(np.ascontiguousarray(rgb, np.uint8), m, (SIDE, SIDE), flags=cv2.INTER_AREA,
                         borderMode=cv2.BORDER_REPLICATE)
    g = SIDE // PATCH
    w = cv2.resize(mask[y0:y0 + n, x0:x0 + n].astype(np.float32), (g, g), interpolation=cv2.INTER_AREA).reshape(-1)
    model = _get_model()
    net = model.model
    out = []
    with torch.no_grad():
        x = torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1)[None]
        t = net.conv1((x - model.mean) / model.std).flatten(2).permute(0, 2, 1)
        extra = net.extra_embeddings[None]
        t = torch.cat([extra, net.class_embedding.reshape(1, 1, -1) + net.positional_embedding[:1][None],
                       t + net.positional_embedding[1:][None]], 1)
        t = net.ln_pre(t).permute(1, 0, 2)
        blocks_ = list(net.transformer.resblocks.children())
        for i in range(max(blocks)):
            t = blocks_[i](t)
            if i + 1 in blocks:
                v = t[-g * g:, 0].numpy().astype(np.float64)
                out.append(v.T @ w / max(float(w.sum()), 1e-6))
    return out


HANG_PX = 3                       # canvas pixels of a row that must be locs on a side


def hang(mask, q, crown_u) -> float:
    """How far the locs hang under the ear's bottom (eye-to-chin units, as hair_geometry's 'back'; -1: not at all): the
    lowest row with HANG_PX pixels of a piece of the side mask that starts within 0.6 of the ear's bottom, the longer
    side."""
    import cv2
    from .catalogue_match import SIDE_EAR_U
    eye_y, u, xa, xb, brow_y, crown_y = hd._frame(q, crown_u)
    ear = eye_y + SIDE_EAR_U * u
    joined = cv2.morphologyEx(np.asarray(mask, np.uint8), cv2.MORPH_CLOSE, np.ones((5, 3), np.uint8))
    n, lab = cv2.connectedComponents(joined)
    low = -1.0
    for i in range(1, n):
        rows = np.nonzero((lab == i).sum(1) >= HANG_PX)[0]
        if len(rows) and rows[0] <= ear + 0.6 * u:
            low = max(low, (rows[-1] - ear) / u)
    return float(low)


def unit(e) -> np.ndarray:
    """The embedding at a fixed length (the detector's scale)."""
    e = np.asarray(e, float)
    return 20.0 * e / np.maximum(np.linalg.norm(e, axis=-1, keepdims=True), 1e-9)


@dataclass
class Linear:
    """P = logistic(((x - mu) / sd) . w + b)."""
    mu: np.ndarray
    sd: np.ndarray
    w: np.ndarray
    b: float

    def p(self, x):
        z = (np.asarray(x, float) - self.mu) / self.sd @ self.w + self.b
        return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


@dataclass
class LocsModel:
    first: Linear                 # over features
    second: Linear                # over unit(embed)
    gate_p: float
    min_p: float

    def to_arrays(self) -> dict:
        out = {'features_hash': np.array(feature_fingerprint()), 'gate_p': np.float64(self.gate_p),
               'min_p': np.float64(self.min_p)}
        for name in ('first', 'second'):
            for k in ('mu', 'sd', 'w', 'b'):
                out[f'{name}_{k}'] = np.asarray(getattr(getattr(self, name), k), float)
        return out

    @classmethod
    def from_arrays(cls, z) -> 'LocsModel':
        if str(z['features_hash']) != feature_fingerprint():
            raise FileNotFoundError(f'{MODEL} was made for other features: run tools\\train_locs.py train again')
        one, two = (Linear(z[f'{n}_mu'], z[f'{n}_sd'], z[f'{n}_w'], float(z[f'{n}_b'])) for n in ('first', 'second'))
        return cls(one, two, float(z['gate_p']), float(z['min_p']))


def feature_fingerprint() -> str:
    """16 hex digits over this module's feature code and constants: a model trained on other code is refused."""
    import hashlib
    import inspect
    h = hashlib.sha256()
    for fn in (fine_canvas, region, features, side_mask, embed, unit):
        h.update(inspect.getsource(fn).encode())
    h.update(repr((FINE, LOW_U, HAIR_P, DARK, BLURS, LINES, MIN_PX, NAMES, SQUARE, SIDE, PATCH, BLOCK,
                   hd.feature_fingerprint())).encode())
    return h.hexdigest()[:16]


_loaded = {}


def load_model(path: Path = None) -> LocsModel:
    """The trained model (MODEL by default; cached while the file is unchanged). FileNotFoundError when missing or made
    for other features."""
    path = Path(MODEL if path is None else path)
    if not path.is_file():
        raise FileNotFoundError(f'{path} is missing: run tools\\train_locs.py train')
    st = path.stat()
    key = (str(path.resolve()), st.st_size, st.st_mtime_ns)
    if key not in _loaded:
        with np.load(path, allow_pickle=False) as z:
            _loaded[key] = LocsModel.from_arrays({k: z[k] for k in z.files})
    return _loaded[key]


@dataclass
class LocsReading:
    locs: bool
    p: float                      # P(locs) of step 2; 0 when step 1 already said no
    hang: float = -1.0            # locs only: how far they reach under the ear's bottom (hang)
    missing: str = ''             # step 2 could not run: what is missing (then locs is False)


def read(rgb, points, reading, crown_u, model: LocsModel = None) -> LocsReading:
    """Whether locs, braids or twists hang beside the face of a photo with its hairdetect reading (read_hair).
    SHeaP's network is optional (PyTorch and a 348 MB model, both opt-in): without it nobody gets locs, and `missing`
    says why."""
    model = load_model() if model is None else model
    if model.first.p(features_of(rgb, points, reading, crown_u)) < model.gate_p:
        return LocsReading(False, 0.0)
    cv = reading.canvas
    mask = side_mask(rgb, cv, reading.proba[..., hd.PIXEL_CLASSES.index('hair')], skin._lab(cv.skin), crown_u)
    try:
        e = embed(rgb, points, mask, (BLOCK,))[0]
    except (ImportError, FileNotFoundError) as err:
        return LocsReading(False, 0.0, missing=str(err).splitlines()[0])
    p = float(model.second.p(unit(e)))
    return LocsReading(True, p, hang(mask, cv.q, crown_u)) if p >= model.min_p else LocsReading(False, p)
