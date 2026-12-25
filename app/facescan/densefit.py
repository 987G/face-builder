"""A whole 3D head -> the game's own face-editor values: one head-shape preset (or none) and the 149 shape sliders.

The dense counterpart of shapefit.match_shape: instead of 468 face points it fits every head01 vertex of a target head
in BASE_HEAD's layout (a player's sculpted head, or headmodel.predict_head's prediction), vertex to vertex. Moved here
from the ceiling test (evidence\\v2-ceiling\\fit_ceiling.py), which reached 2.6-3.3 mm face RMS on Judge, Ohtani and
Betts.

Model (as shapefit, over every head01 vertex): head01 = P(preset) + C d, P = the blank head plus the preset's shape,
d = t - t_neutral per slider, t = (value - 1) / 100, C's column = the vertices' motion per unit t. The three paired
sliders (38, 67, 143) get one column per side; a solve that uses both sides solves each side alone and keeps the
better. The neck shapes the game zeroes after the slider loop get no column. Mouth_Fix (derived from four sliders) is
recomputed from the sliders between rounds and held fixed in the next solve.

Fit (fit_weights per vertex: triangle area; the neck below the chin x NECK_WEIGHT; the eye backing (part 1) 0):
1. the target is turned, shifted and uniformly scaled onto the candidate head (similarity, fit weights): only shape is
   fitted, not size or pose;
2. bounded least squares of the sliders (bounded_lsq, t in [-0.01, 0.99] = values 0..100), with a tiny
   ridge EPS that only keeps the solve stable (no pull toward neutral);
3. ROUNDS times: align again to the shaped head, update Mouth_Fix, solve again.
Preset choice (allow_preset): every candidate (no preset and every preset of the body) is first costed in one cheap
unbounded solve; the SCREEN best by that cost, and "no preset", get the full bounded fit, and the lowest weighted
error wins. (On the ceiling players the full search over all 116 picked a preset within the screened set.)
Values: round(1 + 100 t) clipped to 0..100 for every fitted slider; every other shape slot gets round(neutral value)
clipped to 0..100. No shape slot is ever 0xFF (in game 0xFF keeps the career's old face). rms_mm is measured on the
real head the rounded values make (editormodel.head_for, Mouth_Fix included): weighted RMS vertex distance after a
final alignment, in the target's own millimetres.
aim (headshape.SliderAim, optional): besides the surface, the proportions of the target head. Every vertex counts by
its area, so a head could fit within 2 mm and still miss eye tilt or nose width by 0.4 of the players' spread; with
AIM_MM2 the miss is 0.05-0.1 at the same surface error (40 validation players, look 8). Its rows are added to the same
least squares, linearised at each round's head, and count in the candidates' errors.
The forehead and skull top are fitted like the rest of the head: the target's forehead is data, not a guess.
"""
from dataclasses import dataclass

import numpy as np

from .appearance import UNTOUCHED, Appearance
from .editormodel import (FEMALE_PRESETS, MALE_PRESETS, MOUTH_FIX, MOUTH_FIX_RAMPS, N_VALUES, NECK_SHAPES,
                          SHAPE_SLOTS, EditorModel, _ramp, head_for, neutral_value, preset_shape, weights)
from .correspond import similarity
from .shapefit import NOT_SHAPE_VALUES, PAIRED, T_HI, T_LO, ShapeFit

FT = 304.8
N_HEAD01 = 3253
N_PART0 = 3125           # head01 part 0; part 1 (3125..3252) is the eye backing
NECK_WEIGHT = 0.15
EPS = 1e-6               # ridge on unit-sum weights: numerical stability only
ROUNDS = 6
AIM_MM2 = 8.0            # mm^2 of surface error that one spread of error in the aim's values weighs (mean over them)
SCREEN = 8               # presets given the full bounded fit after the cheap ranking


def regions(head):
    """(face, head, neck) boolean masks over the head01 vertices of the base head (mm frame: y up, z forward).
    face: brows to chin, ear to ear (y 28..186 mm, z >= 0); neck: below y 25 mm; head: part 0 minus the neck."""
    p = head.pos[:N_HEAD01] * FT
    part0 = np.arange(N_HEAD01) < N_PART0
    face = part0 & (p[:, 1] >= 28) & (p[:, 1] <= 186) & (p[:, 2] >= 0)
    neck = part0 & (p[:, 1] < 25)
    return face, part0 & ~neck, neck


def vertex_areas(head, pos=None):
    """(3253,) one third of the area of the triangles around each head01 vertex (units of pos squared)."""
    p = (head.pos if pos is None else pos)[:N_HEAD01]
    t = head.tris
    a = np.linalg.norm(np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]), axis=1) / 6
    out = np.zeros(N_HEAD01)
    for k in range(3):
        np.add.at(out, t[:, k], a)
    return out


def fit_weights(head):
    """(3253,) unit-sum vertex weights of the fit: area; neck x NECK_WEIGHT; eye backing 0."""
    face, headm, neck = regions(head)
    a = vertex_areas(head)
    w = a * (face | headm) + a * neck * NECK_WEIGHT
    return w / w.sum()


def align(src, dst, w):
    """src moved onto dst by the weighted similarity (rotation, shift, uniform scale); returns (moved, scale)."""
    s, r, t = similarity(src, dst, w)
    return s * src @ r.T + t, s


@dataclass
class _Basis:
    w: np.ndarray            # (3253,) fit weights
    p_blank: np.ndarray      # (3253, 3) mm, the blank head of the body
    deltas: np.ndarray       # (335, 3253, 3) mm per unit weight
    cols: np.ndarray         # (3253, 3, k) mm per unit t
    a: np.ndarray            # (3 x 3253, k) weighted columns
    r: np.ndarray            # (k, k) upper triangle, a^T a + EPS = r^T r
    lo: np.ndarray
    hi: np.ndarray
    var_slot: np.ndarray
    t0: dict                 # slot -> t at neutral


_bases = {}


def _basis(model: EditorModel, head, female: bool) -> _Basis:
    key = (id(model), id(head), female)
    if key in _bases:
        return _bases[key]
    tb = model.tables
    w = fit_weights(head)
    sw = np.sqrt(w)[:, None]
    d = model.deltas[:, :N_HEAD01].astype(np.float64) * FT
    p_blank = model.base[:N_HEAD01] * FT + np.tensordot(weights(model, Appearance.blank(), female), d, axes=1)
    pairs = {p: (p, n) for p, n in tb.pairs}
    vars_, t0 = [], {}
    for slot in SHAPE_SLOTS:
        shapes = np.flatnonzero(tb.slot == slot)
        t0[slot] = (neutral_value(model, slot) - 1) / 100
        pair = next((pairs[s] for s in shapes if s in pairs), None)
        if pair:
            p, n = pair
            k = tb.lohi[p][1] + tb.lohi[n][1]
            vs = [(slot, k * d[p], 0.0, T_HI - t0[slot]), (slot, -k * d[n], T_LO - t0[slot], 0.0)]
        else:
            s = shapes[0]
            if s in NECK_SHAPES:
                continue
            lo, hi = tb.lohi[s]
            vs = [(slot, (hi - lo) * d[s], T_LO - t0[slot], T_HI - t0[slot])]
        vars_ += [v for v in vs if np.abs(v[1]).max() > 1e-6]
    cols = np.stack([v[1] for v in vars_], -1)
    k = len(vars_)
    a = (cols * sw[:, :, None]).reshape(-1, k)
    r = np.linalg.cholesky(a.T @ a + EPS * np.eye(k)).T
    b = _Basis(w=w, p_blank=p_blank, deltas=d, cols=cols, a=a, r=r, lo=np.array([v[2] for v in vars_]),
               hi=np.array([v[3] for v in vars_]), var_slot=np.array([v[0] for v in vars_]), t0=t0)
    _bases[key] = b
    return b


def _project(basis, target, p):
    """(y, rest): the weighted problem reduced to k rows: |a x - b|^2 = |r x - y|^2 + rest."""
    from scipy.linalg import solve_triangular
    b = (np.sqrt(basis.w)[:, None] * (target - p)).ravel()
    y = solve_triangular(basis.r, basis.a.T @ b, trans='T')
    return y, float(b @ b - y @ y)


def _project_aimed(basis, target, p, j, e):
    """_project with the aim's rows added: (r, y, rest) of |a x - b|^2 + AIM_MM2 / K |j x - e|^2."""
    from scipy.linalg import solve_triangular
    m = AIM_MM2 / len(e)
    r = np.linalg.cholesky(basis.r.T @ basis.r + m * j.T @ j).T
    b = (np.sqrt(basis.w)[:, None] * (target - p)).ravel()
    y = solve_triangular(r, basis.a.T @ b + m * j.T @ e, trans='T')
    return r, y, float(b @ b + m * e @ e - y @ y)


def bounded_lsq(r, y, lo, hi, tol=1e-10) -> np.ndarray:
    """argmin |r x - y|^2 with lo <= x <= hi, r square and of full rank (so there is one answer). Primal-dual active
    sets: guess which sliders sit at a limit, solve the rest, correct the guess by the sliders that left their range
    and the limits that pull the wrong way; a guess that needs no correction is the answer. It takes a few small
    solves where scipy's bvls frees one slider at a time (half of a match's time went there). A cycle (rare, not seen
    on the players' heads) falls back to bvls."""
    h, g = r.T @ r, r.T @ y
    x = np.clip(np.linalg.solve(h, g), lo, hi)
    side = np.where(x <= lo, -1, np.where(x >= hi, 1, 0))
    seen = set()
    while side.tobytes() not in seen:
        seen.add(side.tobytes())
        free = side == 0
        x = np.where(side < 0, lo, hi)
        if free.any():
            x[free] = np.linalg.solve(h[np.ix_(free, free)], g[free] - h[np.ix_(free, ~free)] @ x[~free])
        pull = g - h @ x                                # what each slider still wants: + up, - down
        eps = tol * max(1.0, float(np.abs(g).max()))
        new = np.where(free, np.where(x < lo - tol, -1, np.where(x > hi + tol, 1, 0)),
                       np.where(side * pull >= -eps, side, 0))
        if (new == side).all():
            return np.clip(x, lo, hi)
        side = new
    from scipy.optimize import lsq_linear
    return lsq_linear(r, y, bounds=(lo, hi), method='bvls').x


def _solve(basis, target, p, aim_rows=None):
    if aim_rows is None:
        r, (y, rest) = basis.r, _project(basis, target, p)
    else:
        r, y, rest = _project_aimed(basis, target, p, *aim_rows)

    def run(on):
        x = np.zeros(len(on))
        x[on] = bounded_lsq(r[:, on], y, basis.lo[on], basis.hi[on])
        return x, float(((r @ x - y) ** 2).sum()) + rest
    on = np.ones(len(basis.lo), bool)
    d, cost = run(on)
    for slot in PAIRED:                       # a pair may sit on one side of neutral only: keep the better side
        ids = np.flatnonzero(basis.var_slot == slot)
        if len(ids) == 2 and (np.abs(d[ids]) > 1e-9).all():
            tries = []
            for drop in ids:
                o = on.copy()
                o[drop] = False
                tries.append((*run(o), o))
            d, cost, on = min(tries, key=lambda x: x[1])
    return d, cost


def _t_per_slot(basis, d):
    out = {}
    for slot, dv in zip(basis.var_slot, d):
        out[int(slot)] = out.get(int(slot), basis.t0[int(slot)]) + dv
    return out


def _mouth_fix(model, basis, tt):
    tb = model.tables
    tot = 0.0
    for sh, a, b, c, d in MOUTH_FIX_RAMPS:
        slot = int(tb.slot[sh])
        t = min(max(tt.get(slot, basis.t0[slot]), T_LO), T_HI)
        lo, hi = tb.lohi[sh]
        tot += _ramp(lo + (hi - lo) * t, a, b, c, d)
    return tot


def _preset_head(basis, hs):
    return basis.p_blank if hs == UNTOUCHED else basis.p_blank + basis.deltas[preset_shape(hs)]


def _fit_candidate(model, basis, target, hs, aim=None):
    """(weighted mean squared error in the target's mm, with an aim plus AIM_MM2 x its mean squared error, d) of one
    candidate."""
    p = _preset_head(basis, hs)
    d = np.zeros(len(basis.lo))
    mf = np.zeros_like(p)
    for _ in range(ROUNDS):
        m = p + mf + basis.cols @ d
        q, _ = align(target, m, basis.w)
        rows = None
        if aim is not None:
            j = aim.slopes(m, basis.cols)
            rows = j, aim.miss(m) + j @ d
        d, _ = _solve(basis, q - mf, p, rows)
        mf = _mouth_fix(model, basis, _t_per_slot(basis, d)) * basis.deltas[MOUTH_FIX]
    m = p + mf + basis.cols @ d
    q, s = align(target, m, basis.w)
    cost = float((basis.w[:, None] * (q - m) ** 2).sum() / s ** 2)
    return cost + (AIM_MM2 * float(np.mean(aim.miss(m) ** 2)) if aim is not None else 0.0), d


def _rank(basis, target, candidates):
    """Candidates by the cost of one unbounded solve after aligning to each candidate's neutral head."""
    out = []
    for hs in candidates:
        p = _preset_head(basis, hs)
        q, s = align(target, p, basis.w)
        out.append((_project(basis, q, p)[1] / s ** 2, hs))
    return [hs for _, hs in sorted(out)]


def values_for(model: EditorModel, tt: dict) -> bytes:
    """194 value bytes: slots 0..33 = 0; each shape slot round(1 + 100 t) or, when not fitted, round(neutral),
    clipped to 0..100; 183..193 = 0xFF."""
    values = bytearray(N_VALUES)
    values[NOT_SHAPE_VALUES:] = bytes([UNTOUCHED]) * (N_VALUES - NOT_SHAPE_VALUES)
    for slot in SHAPE_SLOTS:
        v = 1 + 100 * tt[slot] if slot in tt else neutral_value(model, slot)
        values[slot] = int(min(max(round(v), 0), 100))
    return bytes(values)


def fit_editor(target_pos_ft, model: EditorModel, body: str = 'male', allow_preset: bool = True, *,
               head, aim=None) -> ShapeFit:
    """The preset and slider values whose head best matches a whole head in BASE_HEAD's vertex layout
    ((3861, 3) or (3253, 3) feet; only head01 is fitted). head: gamehead.load_head's GameHead (triangles for the
    vertex areas). allow_preset=False: no preset (head_shape 0xFF), the sliders alone. yaw_deg is 0 (no picture).
    aim: headshape.SliderAim, proportions to meet besides the surface (module notes)."""
    target = np.asarray(target_pos_ft, float)
    if target.ndim != 2 or target.shape[0] < N_HEAD01 or target.shape[1] != 3:
        raise ValueError(f'expected a (3861, 3) head, got {target.shape}')
    if not np.isfinite(target[:N_HEAD01]).all():
        raise ValueError('target head contains NaN or infinity')
    if body not in ('male', 'female'):
        raise ValueError(f"body must be 'male' or 'female', got {body!r}")
    female = body == 'female'
    basis = _basis(model, head, female)
    target = target[:N_HEAD01] * FT
    if allow_preset:
        ranked = _rank(basis, target, (UNTOUCHED, *(FEMALE_PRESETS if female else MALE_PRESETS)))
        candidates = list(dict.fromkeys([*ranked[:SCREEN], UNTOUCHED]))
    else:
        candidates = [UNTOUCHED]
    best = min((_fit_candidate(model, basis, target, hs, aim) + (hs,) for hs in candidates), key=lambda c: c[0])
    _, d, hs = best
    values = values_for(model, _t_per_slot(basis, d))
    app = Appearance.blank()
    app.values[:] = values
    app.head_shape = hs
    final = head_for(model, app, female)[:N_HEAD01] * FT
    q, s = align(target, final, basis.w)
    rms = float(np.sqrt((basis.w * ((q - final) ** 2).sum(1)).sum()) / s)
    return ShapeFit(head_shape=hs, values=values, rms_mm=rms, yaw_deg=0.0,
                    notes=[f'dense fit of a whole head: {len(candidates)} candidates fitted'])


def region_error(pos_ft, target_ft, head, region='face'):
    """(RMS, 95th percentile) mm of the vertex distance between a head and a target head, both in BASE_HEAD's layout,
    after the target is aligned onto the head (fit weights), in the target's own millimetres, area-weighted over a
    region of regions(): 'face' (brows to chin, ear to ear) or 'head' (head01 without the neck)."""
    face, headm, _ = regions(head)
    m = {'face': face, 'head': headm}[region]
    pos = np.asarray(pos_ft, float)[:N_HEAD01] * FT
    q, s = align(np.asarray(target_ft, float)[:N_HEAD01] * FT, pos, fit_weights(head))
    d = np.linalg.norm(q - pos, axis=1)[m] / s
    a = vertex_areas(head)[m]
    w = a / a.sum()
    o = np.argsort(d)
    return float(np.sqrt(w @ d ** 2)), float(d[o][np.searchsorted(np.cumsum(w[o]), 0.95)])
