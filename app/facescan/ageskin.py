"""Age on the skin from a photo (Face Scan v2, T7 stage B): forehead lines, eye bags, crow's feet, smile lines and the
overall age, read from the face and turned into the editor's age layers (slots 4 FOREHEAD_WRINKLES, 6 EYE_BAGS,
7 CROWS_FEET, 8 SMILE_LINES, 24 SKIN_AGED; values 0..100).

Features (features()): the face is cut upright at NORM_W pixels per face width (aging.region_crops 'face'); its
lightness is divided by the photo's own skin lightness (median of the nose and upper cheeks), so a line is "this much
darker than this man's skin". Lines are dark valleys: the larger eigenvalue of the Hessian of lightness at SCALES
(Gaussian sigma in pixels), clipped at 0 and scale-normalised (x sigma^2). Per area (AREAS) over its skin pixels
(the area's box, minus eyes, brows, lips and nostrils, minus pixels whose colour is far from the skin's: hair, beard,
caps, glasses frames, background): the mean and the 90th percentile per scale, plus the valley across the expected
line direction (forehead: horizontal lines; folds: across the nose-to-mouth line); and two broad numbers, the
area's median lightness against the skin's (shadowed bags, creases) and the spread of a band-pass of lightness
(BLOTCH: mottled, uneven skin, which is how the game draws its age layers). The line and mottling numbers are also
given as a log ratio to the same number on the nose, which no age line crosses: the photo's own sharpness and grain
cancel.
An area with too few skin pixels (covered) gets NaN numbers and a 'seen' share below MIN_SEEN.
The detectors (read_layers) are per-layer logistic models stored in data\\aging_model.npz (tools\\train_aging.py
`train`; gitignored: built from CelebA-HQ / MLB / Commons photos and our labels): classes none / light / heavy-or-deep
from an expected class with thresholds chosen on validation, then a value per class (none = 0 always; light and deep
chosen so the game's render of the layer matches the label). Crow's feet and smile lines are scored at rest (AT_REST:
no smile or squint number reaches their score); a smile (or, for crow's feet, a squint) of SMILE_ON or more only
switches to their smile thresholds, which are never looser than the normal ones, so an expression cannot add or
deepen these lines by itself (Task T7 fix round 1)."""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import aging

DATA = Path(__file__).resolve().parent / 'data'
MODEL = DATA / 'aging_model.npz'
NORM_W = 400.0                      # pixels per face width in the measuring view
SCALES = (1.0, 2.0, 3.5)            # Hessian sigma, pixels at NORM_W
BLOTCH = (2.0, 8.0)                 # band-pass (Gaussian sigmas, pixels at NORM_W) for mottled skin
MIN_SEEN = 0.25                     # share of an area's box that must be skin for its numbers
LAYERS = ('forehead', 'eye_bags', 'crows_feet', 'smile_lines')
SLOTS = {'forehead': 4, 'eye_bags': 6, 'crows_feet': 7, 'smile_lines': 8, 'overall_age': 24}
AREAS = ('forehead', 'undereye', 'corners', 'folds', 'cheeks', 'nose')
# MediaPipe outlines (picture-left eye first) that are never skin
EYE_L = (33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246)
EYE_R = (263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466)
BROW_L = (70, 63, 105, 66, 107, 55, 65, 52, 53, 46)
BROW_R = (300, 293, 334, 296, 336, 285, 295, 282, 283, 276)
LIPS = (61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185)
BLENDSHAPES = ('mouthSmileLeft', 'mouthSmileRight', 'eyeSquintLeft', 'eyeSquintRight', 'browInnerUp',
               'browOuterUpLeft', 'browOuterUpRight', 'browDownLeft', 'browDownRight', 'jawOpen', 'cheekSquintLeft',
               'cheekSquintRight', 'eyeBlinkLeft', 'eyeBlinkRight')


def view(rgb, points):
    """(rgb view, tracker points in view pixels, view pixels per face width): the face cut upright at about NORM_W
    pixels per face width (aging's 'face' region, square)."""
    cx, cy, hw, hh = aging.fit_box(aging.region_box(points, 'face')[0], (1, 1))
    n = int(round(2 * hw * NORM_W))
    v = aging.region_crops(rgb, points, 'face', (n, n))[0]
    q = aging.face_units(points)
    return v, (q - [cx - hw, cy - hh]) * (n / (2 * hw)) - 0.5, n / (2 * hw)


def _poly(mask, pts, grow):
    import cv2
    p = np.asarray(pts, np.float64)
    c = p.mean(0)
    d = p - c
    r = np.linalg.norm(d, axis=1, keepdims=True)
    p = c + d * (1 + grow / np.maximum(r, 1e-6))
    cv2.fillPoly(mask, [np.round(p).astype(np.int32)], 1)


def area_masks(points_v, k, shape):
    """{area: bool mask} in the view (points_v: tracker points in view pixels; k: pixels per face width)."""
    import cv2
    h, w = shape
    q = points_v
    not_skin = np.zeros((h, w), np.uint8)
    for outline, grow in ((EYE_L, 0.025), (EYE_R, 0.025), (BROW_L, 0.015), (BROW_R, 0.015), (LIPS, 0.015)):
        _poly(not_skin, q[list(outline), :2], grow * k)
    for i in (98, 327):                                  # nostrils
        cv2.circle(not_skin, tuple(int(round(t)) for t in q[i, :2]), int(round(0.035 * k)), 1, -1)
    out = {}

    def box(x0, x1, y0, y1):
        m = np.zeros((h, w), np.uint8)
        x0, x1 = sorted((x0, x1))
        y0, y1 = sorted((y0, y1))
        m[max(0, int(round(y0))):max(0, int(round(y1))), max(0, int(round(x0))):max(0, int(round(x1)))] = 1
        return m

    X, Y = q[:, 0], q[:, 1]
    brow_top = (Y[105] + Y[334]) / 2
    out['forehead'] = box(X[70] + 0.02 * k, X[300] - 0.02 * k, Y[10] - 0.08 * k, brow_top - 0.02 * k)
    out['undereye'] = (box(X[33], X[133], Y[145] + 0.015 * k, Y[145] + 0.12 * k) |
                       box(X[362], X[263], Y[374] + 0.015 * k, Y[374] + 0.12 * k))
    out['corners'] = (box(X[33] - 0.17 * k, X[33] - 0.01 * k, Y[33] - 0.08 * k, Y[33] + 0.09 * k) |
                      box(X[263] + 0.01 * k, X[263] + 0.17 * k, Y[263] - 0.08 * k, Y[263] + 0.09 * k))
    folds = np.zeros((h, w), np.uint8)
    for wing, corner, out_x in ((129, 61, -1), (358, 291, 1)):
        a = q[wing, :2]
        b = q[corner, :2] + [out_x * 0.03 * k, 0.05 * k]
        n = np.array([-(b - a)[1], (b - a)[0]])
        n = n / max(np.linalg.norm(n), 1e-6) * 0.045 * k
        cv2.fillPoly(folds, [np.round([a - n, a + n, b + n, b - n]).astype(np.int32)], 1)
    out['folds'] = folds
    out['cheeks'] = (box(X[205] - 0.05 * k, X[205] + 0.05 * k, Y[205] - 0.05 * k, Y[205] + 0.05 * k) |
                     box(X[425] - 0.05 * k, X[425] + 0.05 * k, Y[425] - 0.05 * k, Y[425] + 0.05 * k))
    out['nose'] = box(X[6] - 0.035 * k, X[6] + 0.035 * k, Y[6] + 0.02 * k, Y[1] - 0.04 * k)
    return {a: (m.astype(bool), not_skin.astype(bool)) for a, m in out.items()}


def fold_normal(points_v):
    """Unit normal of each side's nose-wing -> mouth-corner line (picture-left first)."""
    out = []
    for wing, corner in ((129, 61), (358, 291)):
        d = points_v[corner, :2] - points_v[wing, :2]
        n = np.array([-d[1], d[0]])
        out.append(n / max(np.linalg.norm(n), 1e-6))
    return out


def feature_names() -> list:
    names = []
    for a in AREAS:
        names.append(f'{a}_seen')
        for s in SCALES:
            names += [f'{a}_mean_s{s:g}', f'{a}_p90_s{s:g}']
        if a in ('forehead', 'folds'):
            names += [f'{a}_across_s{s:g}' for s in SCALES]
        names += [f'{a}_dark', f'{a}_blotch']
    for a in AREAS[:-1]:
        for s in SCALES:
            names += [f'{a}_rel_mean_s{s:g}', f'{a}_rel_p90_s{s:g}']
        names.append(f'{a}_rel_blotch')
    names += ['log_face_px', 'skin_L']
    return names


def features(rgb, points) -> np.ndarray:
    """feature_names() numbers for the face at `points` in `rgb` (NaN where an area is covered)."""
    import cv2
    from scipy.ndimage import gaussian_filter
    v, qv, k = view(rgb, points)
    lab = cv2.cvtColor(np.ascontiguousarray(v), cv2.COLOR_RGB2LAB).astype(np.float64)
    masks = area_masks(qv, k, v.shape[:2])
    ref = (masks['nose'][0] | masks['cheeks'][0]) & ~masks['nose'][1]
    grey_out = np.all(v == aging.GREY, axis=2)                  # outside the picture
    if ref.sum() < 20:
        ref = ~grey_out
    l0, a0, b0 = (float(np.median(lab[..., c][ref])) for c in range(3))
    skin_colour = ((np.hypot(lab[..., 1] - a0, lab[..., 2] - b0) < 14) &
                   (lab[..., 0] > 0.55 * l0) & (lab[..., 0] < 1.6 * l0 + 10) & ~grey_out)
    light = lab[..., 0] / max(l0, 1.0)
    hess = {}
    for s in SCALES:
        ixx = gaussian_filter(light, s, order=(0, 2))
        iyy = gaussian_filter(light, s, order=(2, 0))
        ixy = gaussian_filter(light, s, order=(1, 1))
        lam = (ixx + iyy) / 2 + np.sqrt(((ixx - iyy) / 2) ** 2 + ixy ** 2)
        hess[s] = (np.maximum(lam, 0) * s * s, ixx, iyy, ixy)
    band = gaussian_filter(light, BLOTCH[0]) - gaussian_filter(light, BLOTCH[1])     # mottled, uneven skin
    normals = fold_normal(qv)
    width = v.shape[1]
    stats = {}
    out = []
    for a in AREAS:
        box, not_skin = masks[a]
        m = box & ~not_skin & skin_colour
        seen = float(m.sum() / max(box.sum(), 1))
        out.append(seen)
        ok = seen >= MIN_SEEN and m.sum() >= 30
        for s in SCALES:
            val = hess[s][0][m] if ok else None
            st = (float(val.mean()), float(np.percentile(val, 90))) if ok else (np.nan, np.nan)
            stats[(a, s)] = st
            out += list(st)
        if a == 'forehead':
            for s in SCALES:
                out.append(float((np.maximum(hess[s][2], 0) * s * s)[m].mean()) if ok else np.nan)
        if a == 'folds':
            cols = np.arange(width)[None, :]
            left = np.broadcast_to(cols < width / 2, m.shape)
            for s in SCALES:
                if not ok:
                    out.append(np.nan)
                    continue
                _, ixx, iyy, ixy = hess[s]
                acc = []
                for side, (nx, ny) in zip((left, ~left), normals):
                    d = ixx * nx * nx + 2 * ixy * nx * ny + iyy * ny * ny
                    sel = m & side
                    if sel.any():
                        acc.append(np.maximum(d, 0)[sel] * s * s)
                out.append(float(np.concatenate(acc).mean()) if acc else np.nan)
        dark, blotch = (float(np.median(light[m])), float(band[m].std())) if ok else (np.nan, np.nan)
        stats[(a, 'blotch')] = blotch
        out += [dark, blotch]
    for a in AREAS[:-1]:
        for s in SCALES:
            for j in range(2):
                num, den = stats[(a, s)][j], stats[('nose', s)][j]
                out.append(float(np.log((num + 1e-4) / (den + 1e-4))) if np.isfinite(num) and np.isfinite(den)
                           else np.nan)
        num, den = stats[(a, 'blotch')], stats[('nose', 'blotch')]
        out.append(float(np.log((num + 1e-4) / (den + 1e-4))) if np.isfinite(num) and np.isfinite(den) else np.nan)
    out += [float(np.log(aging.face_frame(points)[3])), l0 / 255.0]
    return np.array(out, np.float64)


def blendshape_inputs(scores: dict) -> np.ndarray:
    """The expression numbers the models may use (BLENDSHAPES order; 0 when absent)."""
    return np.array([float((scores or {}).get(n, 0.0)) for n in BLENDSHAPES])


@dataclass
class AgeLayers:
    values: dict                                   # slot -> 0..100
    classes: dict = field(default_factory=dict)    # layer -> 'none' / 'light' / 'deep' (overall_age: young / ...)
    scores: dict = field(default_factory=dict)     # layer -> expected class (0..2)
    notes: list = field(default_factory=list)


def load_model(path: Path = None) -> dict:
    """The detectors (tools\\train_aging.py `train`); FileNotFoundError with one plain line when missing."""
    path = Path(MODEL if path is None else path)
    if not path.is_file():
        raise FileNotFoundError(f'age layer model missing: {path} (tools\\train_aging.py train)')
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


OWN_AGE = (15.0, 85.0)              # own_age is held in this range


def reads_age(model: dict) -> bool:
    """True when a detector reads the face's age."""
    return any('age' in (str(n) for n in v) for k, v in model.items() if k.endswith('__inputs'))


def needs_age(model: dict) -> bool:
    """True when that age must come from the outside age model (aging.estimate_age): the model file has no age reader of
    its own (own_age__*)."""
    return reads_age(model) and 'own_age__coef' not in model


def own_age(rgb, points, model: dict) -> float:
    """Our own age reader: a linear one on SFace's features, learned on MLB players' real ages, retired players' photos
    and young / old celebrities (tools\\train_aging.py own_age). It follows real ages better than the outside model."""
    from .identity import embed
    age = float((embed(rgb, points, 'sface') - model['own_age__mean']) @ model['own_age__coef']
                + model['own_age__intercept'])
    return float(np.clip(age, *OWN_AGE))


WORDS = {'forehead': ('none', 'light', 'deep'), 'eye_bags': ('none', 'light', 'heavy'),
         'crows_feet': ('none', 'light', 'deep'), 'smile_lines': ('none', 'light', 'deep'),
         'overall_age': ('young', 'middle', 'old')}


SMILE_ON = 0.5                      # blendshape level from which a face counts as smiling / squinting
AT_REST = ('crows_feet', 'smile_lines')            # layers scored as if the face had no expression
REST_INPUTS = (*BLENDSHAPES, 'smile', 'squint')    # every expression number: 0 for those layers


def model_inputs(model: dict, feats, blend, age) -> dict:
    """{name: value} of every input a model can use: image features, blendshapes, 'smile', 'squint', 'age', and
    'bags_aux' (the CelebA Bags_Under_Eyes model's logit) when the model has one."""
    d = dict(zip(feature_names(), np.asarray(feats, float)))
    d.update(zip(BLENDSHAPES, np.asarray(blend, float)))
    d['age'] = float(age)
    d['smile'] = (d['mouthSmileLeft'] + d['mouthSmileRight']) / 2
    d['squint'] = (d['eyeSquintLeft'] + d['eyeSquintRight']) / 2
    if 'bags_aux__coef' in model:
        names = [str(n) for n in model['bags_aux__inputs']]
        x = np.array([d.get(n, np.nan) for n in names], float)
        x = np.where(np.isfinite(x), x, model['bags_aux__median'])
        z = (x - model['bags_aux__mean']) / model['bags_aux__scale']
        d['bags_aux'] = float(model['bags_aux__coef'] @ z + model['bags_aux__intercept'][0])
    return d


def at_rest(layer: str, inputs: dict) -> dict:
    """The inputs a layer is scored on: for AT_REST layers every smile / squint number is set to 0 (the face as if it
    did not smile or squint), so an expression can never add lines through the score; others unchanged."""
    if layer not in AT_REST:
        return inputs
    return {**inputs, **{n: 0.0 for n in REST_INPUTS}}


def expected_class(model: dict, layer: str, inputs: dict) -> float:
    """The layer model's expected class 0..2 (P(middle class) + 2 P(top class)) from its inputs (at_rest); missing
    numbers take the training median."""
    names = [str(n) for n in model[f'{layer}__inputs']]
    inputs = at_rest(layer, inputs)
    x = np.array([inputs.get(n, np.nan) for n in names], float)
    x = np.where(np.isfinite(x), x, model[f'{layer}__median'])
    z = (x - model[f'{layer}__mean']) / model[f'{layer}__scale']
    logits = model[f'{layer}__coef'] @ z + model[f'{layer}__intercept']
    p = np.exp(logits - logits.max())
    p /= p.sum()
    return float(p[1] + 2 * p[2])


def expression_guard(layer: str, inputs: dict) -> bool:
    """True when the face's expression makes this layer's lines by itself: a smile (smile lines, crow's feet) or a
    squint (crow's feet only). Such faces are classified with the layer's smile thresholds."""
    smile, squint = inputs.get('smile', 0.0), inputs.get('squint', 0.0)
    if layer == 'smile_lines':
        return smile >= SMILE_ON
    if layer == 'crows_feet':
        return smile >= SMILE_ON or squint >= SMILE_ON
    return False


def classify(model: dict, layer: str, e: float, smiling: bool = False) -> int:
    """0 / 1 / 2 from the expected class and the layer's thresholds. Smiling: the smile thresholds, never looser than
    the normal ones (each cut is the larger of the two), so a smile can only lower a class, never raise it."""
    t1, t2 = model[f'{layer}__thresholds']
    if smiling:
        s1, s2 = model[f'{layer}__smile_thresholds']
        t1, t2 = max(t1, s1), max(t2, s2)
    return 0 if e < t1 else 1 if e < t2 else 2


def layers_from_inputs(model: dict, inputs: dict) -> AgeLayers:
    """A class per layer and its value (model[f'{layer}__values']: none, light, deep; none is 0); 'overall_age' gives
    SKIN_AGED."""
    out = AgeLayers(values={})
    for layer in (*LAYERS, 'overall_age'):
        e = expected_class(model, layer, inputs)
        guard = expression_guard(layer, inputs)
        c = classify(model, layer, e, guard)
        v = int(model[f'{layer}__values'][c])
        out.values[SLOTS[layer]] = v
        out.classes[layer] = WORDS[layer][c]
        out.scores[layer] = round(e, 3)
        out.notes.append(f'{layer} {WORDS[layer][c]} ({e:.2f}{", smiling" if guard else ""}) -> {v}')
    if np.isfinite(inputs.get('age', np.nan)):
        out.notes.append(f'age estimate {inputs["age"]:.0f} (an input only: it reads well above real ages)')
    return out


def smooth_under_cap(age: AgeLayers) -> bool:
    """Under a cap a face that does not read old gets no forehead lines (True when that changed `age`): the brim's edge
    and shadow read as lines. Of 83 such labelled training headshots none has deep lines and 9 light ones; the
    detector called deep 4 times, always wrongly, and light once (look 8: Dustin May)."""
    if age.classes.get('overall_age') == 'old' or age.classes.get('forehead') == WORDS['forehead'][0]:
        return False
    age.notes.append(f'forehead {age.classes["forehead"]} -> none: under a cap, and the face does not read old')
    age.classes['forehead'] = WORDS['forehead'][0]
    age.values[SLOTS['forehead']] = 0
    return True


def read_layers(rgb, points, scores: dict, model: dict, age: float = None) -> AgeLayers:
    """The age layers for the face at `points` in `rgb`; scores: the tracker's blendshapes; age: the age model's
    estimate (aging.estimate_age) when the caller has it."""
    if age is None:
        age = (aging.estimate_age(rgb, points) if needs_age(model) else
               own_age(rgb, points, model) if reads_age(model) else np.nan)
    return layers_from_inputs(model, model_inputs(model, features(rgb, points), blendshape_inputs(scores), age))
