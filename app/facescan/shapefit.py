"""Face points -> the game's own face-editor values: one head-shape preset and the shape sliders (slots 34..182).

What is fitted is the photo's DEVIATION from an average face, not its points: MediaPipe's mesh is not the game head's
surface, so photo points fitted straight to the head's points push every face the same way. The target for the head's
468 matched surface points is
    blank head's points + (photo's points in the head frame - reference average face),
where the reference is the mean of real faces as MediaPipe sees them, wearing the photo's expression (FaceReference:
mean + expression directions per unit EXPRESSIONS group score, learned by tools/make_face_reference.py from the game's
own player card pictures; data/face_reference.npz, gitignored). A smile widens the whole lower face, not just the lips,
so without the expression term every smiling face reads as wide. An average face therefore comes out as the blank head.
In the pose step the candidate head is compared with the photo in the same terms (candidate points - blank points +
reference).

The editor head is linear in its blendshape weights (editormodel), and every slider weight is linear in the slider
parameter t = (value - 1) / 100, so the 468 matched surface points (fit.surface_points at Corr.tri / bary) are
    points(preset, d) = P(preset) + C d,     d = t - t_neutral per slider,
with P = the head of that preset with every slider at neutral, and C's column per slider = the points' motion per unit t.
The three paired sliders (38, 67, 143: one shape above neutral, another below) get one column per side, each side
bounded to its half of the range; when a solve uses both sides of a pair, each side is solved alone and the better kept.
Mouth_Fix (a weight derived from four other sliders) is left out of the linear model; rms_mm is measured on the real
head the chosen values make, Mouth_Fix included.

Steps:
1. preset: every candidate (no preset, and every preset of the body: MALE_PRESETS or FEMALE_PRESETS) is posed to
   the photo with its sliders at neutral (PRESET_PULL 0) and costed. A preset must explain the face by itself: with
   the sliders solved on top of each candidate, the sliders reach most faces from any start and "none" won every
   photo. The best preset is used when its cost is at least PRESET_GAIN below no preset's.
2. pose: fit.pose (weighted similarity, depth counted DEPTH) of the head's points to the photo's points; undoing it
   puts the photo's face in the head frame (mm), its turn and size removed;
3. sliders on top of the chosen preset: bounded ridge least squares (scipy lsq_linear, t in [-0.01, 0.99]) of the
   target minus P, weighted per point (fit.point_weights x expression weight x FaceReference.point_weights, the points
   that vary most between faces counting less, x fit.FOREHEAD_WEIGHT above the eyebrows, where caps and hair sit),
   depth x DEPTH, plus RIDGE x multiplier x d^2 that pulls each slider to neutral (the multiplier: the expressions'
   pull, and PROPORTION_PULL for whole-head proportions and the hairline and temples);
4. once more: pose of the shaped head, sliders again.
Cost = weighted mean of the squared coordinate residuals (mm^2; x, y and DEPTH x z, averaged over the three) (+ ridge
for the sliders). rms_mm is the weighted RMS point distance of the chosen head (depth x DEPTH) after a final pose.

Values: v = round(1 + 100 t) clipped to 0..100. A slider the fit does not set gets its neutral value,
round(neutral_value) clipped to 0..100 (the NECK slots 149-151 cannot reach weight 0; 100 is closest): one whose
full-range motion of the 468 points is under UNSEEN_MM RMS (it cannot be seen from the face, e.g. the back of the
head), one that ends within NEUTRAL_SNAP of neutral, one an expression leaves unfitted, and the forehead sliders
(FOREHEAD_SLOTS: MediaPipe's points above the brows are extrapolated, and caps cover them).
No shape slot is ever 0xFF: in the game an untouched slot keeps the career's old face (the Head Shapes list fills it
in), and a picture replaces the whole face.

Expressions: MediaPipe's expression scores (landmarks.detect_with_scores) say how much of a point's position is
expression, not shape. Per group (EXPRESSIONS), s = the group's largest score; its points count max(0.1, 1 - s) and
its `held` sliders are pulled to neutral 1 + EXPRESSION_PULL x s times as hard. At s >= STRONG_EXPRESSION its `faked`
sliders are not fitted and are written neutral. Nearly every headshot smiles, and MediaPipe's eyeSquint rises with
any smile (cards: median 0.4 even unsmiling), so a smile and a squint fake only what they move directly: the mouth
corners, mouth width and lip thickness (SMILE_SLOTS; the game head has no expression, so a mouth corner pushed up is
a copied smile) and the eyelids. The rest of the mouth and face, and the eyes' size, spacing and height, are fitted
against the reference face wearing the same expression. Closed eyes (eyeBlink), a strong brow and an open jaw leave
their whole tiles neutral.
"""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .appearance import UNTOUCHED, Appearance
from .editormodel import (FEMALE_PRESETS, MALE_PRESETS, N_VALUES, SHAPE_SLOTS, TILES, EditorModel, head_for,
                          neutral_value, preset_shape, weights)
from .errors import BadPicture
from .fit import BROW_UPPER, FOREHEAD_WEIGHT, pose, point_weights, surface_points

RIDGE = 0.02             # mm^2 per unit t^2: pull of each slider toward neutral
DEPTH = 0.4              # weight of depth residuals (MediaPipe's depth is weak), as v1
UNSEEN_MM = 0.3          # a slider moving the 468 points less than this RMS over its full range is written neutral
NEUTRAL_SNAP = 2         # a slider value within this of neutral is written neutral
PRESET_PULL = 0          # the sliders' pull while presets are compared (0: sliders held at neutral)
PRESET_GAIN = 0.10       # a preset is used when, sliders at neutral, it leaves this much less error than none
MAX_YAW_DEG = 35         # a face turned further than this is a bad picture
STRONG_EXPRESSION = 0.5  # a group scoring this or more writes the sliders it fakes neutral
EXPRESSION_PULL = 10     # an expression scoring s pulls the sliders it touches to neutral 1 + EXPRESSION_PULL x s as hard
PROPORTION_PULL = 30     # the sliders below are pulled to neutral this many times as hard: the face region alone
# sees whole-head proportions weakly, and the temples sit under a cap or hair
PROPORTION_SLOTS = (34, 35, 36, 153, 155, 44)   # GlobalScale, HeadScaleX, HeadScaleY, HeadScaleEarsX,
#                                                 FaceRegionScaleXYZ, HeadTemples
# Always written neutral: the sliders that move mainly MediaPipe's points above the brow line (at least 45 % of their
# squared motion of the 468 points; 15 to 28 % for the brow sliders, 24 % for HeadTemples). Those points are
# extrapolated, not seen, and a cap covers them in most headshots.
FOREHEAD_SLOTS = (39, 40, 41, 42, 43, 154, 174, 175)  # HeadTopHeight, ForeheadHeight, ForeheadDepth, HairlineHeight,
#                                                       HairlineDepth, HeadTempleIndent, ForeheadHeightUp, ForeheadDepthOut
FOREHEAD_SHARE = 0.45

REFERENCE = Path(__file__).resolve().parent / 'data' / 'face_reference.npz'

FT = 304.8               # millimetres per foot
T_LO, T_HI = -0.01, 0.99  # slider parameter of values 0 and 100
N_FACE = 468
PAIRED = (38, 67, 143)
AXIS = np.array([1.0, 1.0, DEPTH])
NOT_SHAPE_VALUES = 34    # slots 0..33 are skin layers; written as 0

_LIPS_OUTER = (61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185)
_LIPS_INNER = (78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191)
_LOWER_LIP = (146, 91, 181, 84, 17, 314, 405, 321, 375, 95, 88, 178, 87, 14, 317, 402, 318, 324)
_LIDS = (33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246,
         263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466)
_BROW_LOWER = (46, 53, 52, 65, 55, 276, 283, 282, 295, 285)
_JAW_LINE = (152, 148, 176, 149, 150, 136, 172, 58, 132, 377, 400, 378, 379, 365, 397, 288, 361)
_EYE_CORNERS = (33, 133, 263, 362)
# EYES sliders that shape the lids (a squint moves them) rather than the eyes' place and size
_LID_SLOTS = (61, 62, 63, 64, 169, 170, 171, 176, 177, 178, 179, 180, 181)
# MOUTH sliders a smile fakes: the corners' height, width and depth, the mouth's width, the lips' thickness and width
SMILE_SLOTS = (125, 127, 131, 132, 133, 135, 137, 166)
_tiles = lambda *names: tuple(s for n in names for s in TILES[n])


@dataclass(frozen=True)
class Expression:
    scores: tuple            # MediaPipe expression score names; the group's score is the largest
    points: tuple            # MediaPipe point ids the expression moves (counted less)
    held: tuple              # slider slots pulled harder to neutral as the score rises
    faked: tuple             # slider slots written neutral at STRONG_EXPRESSION or more
    words: str               # the faked sliders in plain words, for notes


# A smile and a squint are expected on a photo: the reference face wears them (FaceReference.expression), only the
# sliders they fake directly are written neutral, and the rest of the face is still fitted. Closed eyes, raised or
# lowered brows and an open jaw leave whole tiles unreadable.
EXPRESSIONS = {
    'smile': Expression(('mouthSmileLeft', 'mouthSmileRight', 'mouthStretchLeft', 'mouthStretchRight'),
                        _LIPS_OUTER + _LIPS_INNER, _tiles('MOUTH', 'FACE'), SMILE_SLOTS,
                        'the mouth corners, mouth width and lip thickness'),
    'squint': Expression(('eyeSquintLeft', 'eyeSquintRight'), tuple(i for i in _LIDS if i not in _EYE_CORNERS),
                         _LID_SLOTS, _LID_SLOTS, 'the eyelids'),
    'blink': Expression(('eyeBlinkLeft', 'eyeBlinkRight'), _LIDS, _tiles('EYES'), _tiles('EYES'), 'the eyes'),
    'brow': Expression(('browInnerUp', 'browOuterUpLeft', 'browOuterUpRight', 'browDownLeft', 'browDownRight'),
                       tuple(BROW_UPPER) + _BROW_LOWER, _tiles('EYEBROWS'), _tiles('EYEBROWS'), 'the eyebrows'),
    'jaw': Expression(('jawOpen', 'mouthLowerDownLeft', 'mouthLowerDownRight'), _JAW_LINE + _LOWER_LIP,
                      _tiles('JAW_CHIN', 'MOUTH'), _tiles('JAW_CHIN', 'MOUTH'), 'the jaw, chin and mouth'),
}


@dataclass
class ShapeFit:
    head_shape: int          # 0..168 preset, 0xFF none
    values: bytes            # 194: slots 0..33 = 0, 34..182 fitted or round(neutral) (never 0xFF), 183..193 = 0xFF
    rms_mm: float            # weighted RMS distance of the chosen head's points to the photo's (depth x DEPTH)
    yaw_deg: float           # the face's turn in the picture (+ = toward the picture's right)
    notes: list = field(default_factory=list)


def _group_score(scores, names):
    return min(max(max((float(scores.get(n, 0.0)) for n in names), default=0.0), 0.0), 1.0)


def group_scores(scores: dict) -> dict:
    """EXPRESSIONS group name -> its largest score (0..1)."""
    return {g: _group_score(scores, e.scores) for g, e in EXPRESSIONS.items()}


def unfitted_slots(scores: dict) -> set:
    """Slider slots not fitted (written neutral) because a strong expression fakes them."""
    out = set()
    for g, s in group_scores(scores).items():
        if s >= STRONG_EXPRESSION:
            out.update(EXPRESSIONS[g].faked)
    return out


def eye_mouth_ratio(p) -> float:
    """Eye-to-mouth height over the outer eye-corner width of 468 head-frame points (y up)."""
    p = np.asarray(p, float)
    eyes, mouth = p[[33, 133, 263, 362]].mean(0), p[[61, 291, 13, 14]].mean(0)
    return float((eyes[1] - mouth[1]) / abs(p[263, 0] - p[33, 0]))


@dataclass
class FaceReference:
    """The average face photos are measured against (head frame, feet), learned from the game's card pictures."""
    mean: np.ndarray             # (468, 3) the average face with no expression
    expression: np.ndarray       # (groups, 468, 3) its move per unit group score
    groups: tuple                # EXPRESSIONS names, in expression's order
    spread: np.ndarray           # (468, 3) per-coordinate spread between faces once expression is accounted for

    def point_weights(self) -> np.ndarray:
        """(468,) weight multipliers: (median spread / the point's spread)^2 in the picture plane, in [0.1, 1]. Points
        that vary most between faces (the forehead under caps and hair, the face outline) are the least reliable."""
        sp = np.linalg.norm(self.spread[:, :2], axis=1)
        return np.clip((np.median(sp) / np.maximum(sp, 1e-12)) ** 2, 0.1, 1.0)


def load_reference(path: Path = REFERENCE) -> FaceReference:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'face reference missing: {path} (make it with tools\\make_face_reference.py)')
    with np.load(path) as z:
        ref = FaceReference(mean=z['mean'].astype(np.float64), expression=z['expression'].astype(np.float64),
                            groups=tuple(str(g) for g in z['groups']), spread=z['spread'].astype(np.float64))
    if set(ref.groups) != set(EXPRESSIONS) or ref.expression.shape != (len(ref.groups), N_FACE, 3):
        raise ValueError(f'{path}: expression groups {ref.groups}, expected {tuple(EXPRESSIONS)}; make it again')
    return ref


def reference_face(ref: FaceReference, scores: dict) -> np.ndarray:
    """(468, 3) feet: the average face wearing these expression scores."""
    gs = group_scores(scores)
    return ref.mean + np.tensordot([gs[g] for g in ref.groups], ref.expression, axes=1)


def expression_weights(scores: dict) -> tuple:
    """(468,) point weight multipliers and (194,) slider ridge multipliers for these expression scores (the
    whole-head proportion sliders always count PROPORTION_PULL times)."""
    pw, rw = np.ones(N_FACE), np.ones(N_VALUES)
    rw[list(PROPORTION_SLOTS)] = PROPORTION_PULL
    for e in EXPRESSIONS.values():
        s = _group_score(scores, e.scores)
        ids = list(e.points)
        pw[ids] = np.minimum(pw[ids], max(0.1, 1 - s))
        rw[list(e.held)] = np.maximum(rw[list(e.held)], 1 + EXPRESSION_PULL * s)
    return pw, rw


def yaw_deg(r):
    """Turn of the face about the vertical axis from a pose rotation (head frame -> camera frame)."""
    return float(np.degrees(np.arctan2(r[0, 2], r[2, 2])))


@dataclass
class _Var:
    slot: int
    col: np.ndarray          # (468, 3) mm per unit t
    lo: float                # bounds of d = t - t_neutral
    hi: float


class _Basis:
    """The linear model of the 468 surface points over presets and sliders (mm, head frame)."""

    def __init__(self, model: EditorModel, corr, head, female):
        t = model.tables
        tri = head.tris[corr.tri]                                               # (468, 3) vertex ids
        self.surf = np.einsum('nk,snkd->snd', corr.bary, model.deltas[:, tri].astype(np.float64)) * FT
        w0 = weights(model, Appearance.blank(), female)      # skin slots 0, sliders untouched, no preset
        self.p0 = surface_points(model.base, head, corr) * FT + np.tensordot(w0, self.surf, axes=1)
        pairs = {p: (p, n) for p, n in t.pairs}
        self.vars, self.t0 = [], {}
        for slot in SHAPE_SLOTS:
            shapes = np.flatnonzero(t.slot == slot)
            t0 = (neutral_value(model, slot) - 1) / 100
            self.t0[slot] = t0
            pair = next((pairs[s] for s in shapes if s in pairs), None)
            if pair:
                p, n = pair
                k = t.lohi[p][1] + t.lohi[n][1]
                vs = [_Var(slot, k * self.surf[p], 0.0, T_HI - t0), _Var(slot, -k * self.surf[n], T_LO - t0, 0.0)]
            else:
                lo, hi = t.lohi[shapes[0]]
                vs = [_Var(slot, (hi - lo) * self.surf[shapes[0]], T_LO - t0, T_HI - t0)]
            motion = max(np.sqrt((np.linalg.norm(v.col, axis=1) ** 2).mean()) * (v.hi - v.lo) for v in vs)
            if motion >= UNSEEN_MM:                # an unseen slider gets no column and is written neutral
                self.vars += vs
        self.cols = np.stack([v.col for v in self.vars], -1)                     # (468, 3, k)
        self.lo = np.array([v.lo for v in self.vars])
        self.hi = np.array([v.hi for v in self.vars])
        self.var_slot = np.array([v.slot for v in self.vars])

    def preset_points(self, hs):
        return self.p0 if hs == UNTOUCHED else self.p0 + self.surf[preset_shape(hs)]


class _Solver:
    """Bounded ridge least squares of d for one photo: the design matrix (columns x point weights, plus the ridge rows)
    is the same for every candidate, so it is reduced once to its k x k triangle R (A^T A = R^T R) and each solve works
    on k rows instead of 3 x 468 + k."""

    def __init__(self, basis, sw, ridge):
        self.basis, self.sw = basis, sw
        k = len(basis.vars)
        self.a = (basis.cols * AXIS[None, :, None] * sw[:, None, None]).reshape(-1, k)
        rr = np.sqrt(RIDGE * ridge[basis.var_slot])
        self.r = np.linalg.cholesky(self.a.T @ self.a + np.diag(rr ** 2)).T

    def solve(self, target_mm, base_mm, active):
        """(d, cost mm^2): weighted mean squared coordinate residual + ridge; only the `active` columns move."""
        from scipy.linalg import solve_triangular
        from scipy.optimize import lsq_linear
        basis = self.basis
        b = ((target_mm - base_mm) * AXIS * self.sw[:, None]).ravel()
        y = solve_triangular(self.r, self.a.T @ b, trans='T')
        rest = float(b @ b - y @ y)

        def run(on):
            x = np.zeros(len(on))
            x[on] = lsq_linear(self.r[:, on], y, bounds=(basis.lo[on], basis.hi[on]), method='bvls').x
            return x, float(((self.r @ x - y) ** 2).sum()) + rest
        on = active.copy()
        d, cost = run(on)
        for slot in PAIRED:                   # a pair may sit on one side of neutral only: keep the better side
            ids = np.flatnonzero(basis.var_slot == slot)
            if len(ids) == 2 and on[ids].all() and (np.abs(d[ids]) > 1e-9).all():
                tries = []
                for drop in ids:
                    o = on.copy()
                    o[drop] = False
                    tries.append((*run(o), o))
                d, cost, on = min(tries, key=lambda x: x[1])
        return d, cost


def _photo_in_head_frame(q, model_mm, w, off):
    """The photo's points in the head frame (mm), as the target for the head's points: the pose fits the photo to
    the model's points minus off (= blank head - reference, the model in the photo's terms) and off is added back."""
    s, r, t = pose((model_mm - off) / FT, q, w, DEPTH)
    return (q - t) @ r / s * FT + off, r


def _rms(target_mm, model_mm, sw):
    return float(np.sqrt(((((target_mm - model_mm) * AXIS) * sw[:, None]) ** 2).sum()))


def _rank_presets(q, basis, w, off, sw, female, ridge, active):
    """[(cost mm^2, head shape)], best first: each candidate (no preset and every preset of the body) with every
    slider at neutral, posed to the photo. A preset must explain the face by itself: with the sliders solved on
    top, the sliders can reach most faces from any start, and the preset says little."""
    out = []
    solver = _Solver(basis, sw / np.sqrt(3), ridge * PRESET_PULL) if PRESET_PULL else None
    for hs in (UNTOUCHED, *(FEMALE_PRESETS if female else MALE_PRESETS)):
        p = basis.preset_points(hs)
        target, _ = _photo_in_head_frame(q, p, w, off)
        if solver is None:
            out.append((float(((((target - p) * AXIS) * sw[:, None]) ** 2).sum() / 3), hs))
        else:
            out.append((solver.solve(target, p, active)[1], hs))
    return sorted(out)


def match_shape(points, image_wh, scores, model: EditorModel, corr, head, body: str = 'male',
                reference=None, allow_preset: bool = True) -> ShapeFit:
    """The preset and slider values whose head best matches the photo's face points, the photo's expression
    discounted. image_wh is the picture size (kept for the caller's log; the fit itself is size-free). reference: a
    FaceReference (default load_reference(); it is given the photo's expression scores) or a fixed (468, 3) feet
    average face. allow_preset=False: no preset (head_shape 0xFF), the sliders alone."""
    points = np.asarray(points, float)
    if points.ndim != 2 or points.shape[0] < N_FACE or points.shape[1] != 3:
        raise ValueError(f'expected (478, 3) face points, got {points.shape}')
    if not np.isfinite(points[:N_FACE]).all():
        raise ValueError('face points contain NaN or infinity')
    if body not in ('male', 'female'):
        raise ValueError(f"body must be 'male' or 'female', got {body!r}")
    female = body == 'female'
    scores = scores or {}
    reference = load_reference() if reference is None else reference
    if isinstance(reference, FaceReference):
        ref = reference_face(reference, scores)
    else:
        ref = np.asarray(reference, float)
    if ref.shape != (N_FACE, 3):
        raise ValueError(f'reference must be (468, 3), got {ref.shape}')
    basis = _Basis(model, corr, head, female)
    off = basis.p0 - ref * FT
    active = ~np.isin(basis.var_slot, [*unfitted_slots(scores), *FOREHEAD_SLOTS])
    q = points[:N_FACE] * np.array([1.0, -1.0, -1.0])
    pw, ridge = expression_weights(scores)
    w = point_weights(head, corr) * pw * (reference.point_weights() if isinstance(reference, FaceReference) else 1.0)
    canon = corr.mp_canonical
    w[canon[:, 1] > canon[list(BROW_UPPER), 1].max()] *= FOREHEAD_WEIGHT    # a cap or hair often hides the forehead
    sw = np.sqrt(w / w.sum())                 # per point: rms_mm is the weighted RMS point distance

    _, r = _photo_in_head_frame(q, basis.preset_points(UNTOUCHED), w, off)
    if abs(yaw_deg(r)) > MAX_YAW_DEG:
        raise BadPicture('the face is turned too far to the side')

    hs = UNTOUCHED
    if allow_preset:
        ranking = _rank_presets(q, basis, w, off, sw, female, ridge, active)
        best, hs = ranking[0]
        if hs != UNTOUCHED and best > (1 - PRESET_GAIN) * dict((h, c) for c, h in ranking)[UNTOUCHED]:
            hs = UNTOUCHED
    solver = _Solver(basis, sw / np.sqrt(3), ridge)     # cost: mean over the three coordinates
    p = basis.preset_points(hs)
    d = np.zeros(len(basis.vars))
    for _ in range(2):
        target, _ = _photo_in_head_frame(q, p + basis.cols @ d, w, off)
        d, _ = solver.solve(target, p, active)

    per_slot = {}                             # t per slider; a pair's two sides add up (one of them is 0)
    for slot, dv in zip(basis.var_slot, d):
        per_slot[int(slot)] = per_slot.get(int(slot), basis.t0[int(slot)]) + dv
    values = bytearray(N_VALUES)
    values[NOT_SHAPE_VALUES:] = bytes([UNTOUCHED]) * (N_VALUES - NOT_SHAPE_VALUES)
    for slot in SHAPE_SLOTS:
        neutral = neutral_value(model, slot)
        values[slot] = min(max(round(neutral), 0), 100)     # NECK 149-151: neutral lies past 100
        if slot in per_slot:
            v = int(np.clip(round(1 + 100 * per_slot[slot]), 0, 100))
            if abs(v - neutral) > NEUTRAL_SNAP:
                values[slot] = v

    app = Appearance.blank()
    app.values[:] = bytes(values)
    app.head_shape = hs
    final = surface_points(head_for(model, app, female), head, corr) * FT
    target, r = _photo_in_head_frame(q, final, w, off)
    notes = []
    for name, s in group_scores(scores).items():
        if s >= STRONG_EXPRESSION:
            notes.append(f'{name} {s:.2f}: {EXPRESSIONS[name].words} left as on the average face')
        elif s >= 0.1:
            notes.append(f'{name} {s:.2f}: {EXPRESSIONS[name].words} held closer to the average face')
    return ShapeFit(head_shape=hs, values=bytes(values), rms_mm=_rms(target, final, sw), yaw_deg=yaw_deg(r),
                    notes=notes)
