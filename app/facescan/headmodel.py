"""Face picture -> a neutral 3D head, learned from the game's own players (their sculpted heads and card pictures).

The game ships about 2,400 sculpted player heads in BASE_HEAD's vertex layout (romfs AND\\CHARACTERS\\HEADS\\<LAST_FIRST>\\
<LAST_FIRST>_HEAD.1.MOD) and card pictures of many of the same players. tools\\make_head_dataset.py pairs them and
reads the face points and the identity features (identity.embed) off each card; tools\\train_headmodel.py trains this
model and writes data\\headmodel.npz (gitignored, game-derived).
Which trained model load_headmodel() reads (model_path): data\\headmodel.npz (ArcFace + SFace features, Task P4) by
default; with the environment variable FACESCAN_HEAD_MODEL=sheap, data\\sheap\\headmodel_sheap.npz, the opt-in
model that also reads SHeaP's head shape code (Task P5: 0.03 mm closer on the test players, but it needs PyTorch, a
348 MB model and a second non-commercial licence). PyTorch is only imported when the SHeaP model is chosen.

Shape space: every sculpt is aligned to the base head (similarity: rotation, shift, uniform scale, densefit's fit
weights), and the aligned heads (all 3,861 vertices: the eyes, teeth and inner mouth move with the head, so they are
carried by the same components) are reduced to a mean and principal components. The components are taken with
per-vertex weights (densefit.fit_weights, and REST_WEIGHT x the median for the vertices it leaves at 0), so the
coefficient distance is the weighted vertex distance.

Inputs (INPUTS): 'identity', the identity features of face-recognition networks (identity.features, the model's
`embedder`: ArcFace 512, SFace 128, or both joined; they need the picture itself); 'landmarks', the 468 face points, turned into the head frame ((x, -y, -z) of MediaPipe's pixels) and
pose-fitted (fit.pose, depth weight DEPTH) to the dataset's mean face, minus that mean face (mm), then the 52
MediaPipe expression scores, so the regression can subtract a smile, then the pose's rotation vector (degrees);
'landmarks2d', the same without the points' depth (the face's frontal proportions: MediaPipe's depth is a guess); or
identity joined with either. Inputs are standardised.

Sculpts that are not likenesses (a generic head given to several players, or the base head itself) are found by
duplicate_sculpts and left out of training and test by tools\\train_headmodel.py.
Predictor (LEARNERS): ridge regression, Gaussian kernel ridge or a small MLP (one tanh layer) from the inputs to the
shape coefficients, each card weighted 1 / the player's card count (every player counts once), or one row per player
(his cards' mean input). The inputs, the learner and its regularisation, per-card or per-player rows and the number of
components kept are chosen on the validation players by the face-region error of the predicted head; the final
model is refitted on training + validation players. The split is by player (split_players): about 70 / 15 / 15 %,
fixed seed, and Judge, Ohtani and Betts always in test.
"""
import collections
import hashlib
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .fit import pose
from .shapefit import DEPTH, yaw_deg

DATA = Path(__file__).resolve().parent / 'data'
DATASET = DATA / 'head_dataset.npz'
HEADMODEL = DATA / 'headmodel.npz'
HEADMODEL_SHEAP = DATA / 'sheap' / 'headmodel_sheap.npz'   # opt-in (MODEL_ENV=sheap); gitignored with SHeaP's weights
MODEL_ENV = 'FACESCAN_HEAD_MODEL'
MODEL_CHOICES = ('', 'default', 'sheap')
FT = 304.8
N_FACE = 468
N_VERTS = 3861
FIXED_TEST = ('JUDGE_AARON', 'OHTANI_SHOHEI', 'BETTS_MOOKIE')
SPLIT_SEED = 'face-scan-v2'
SPLIT = (0.70, 0.15, 0.15)
ALPHAS = tuple(float(a) for a in 10.0 ** np.arange(-1.0, 5.01, 0.5))
MAX_COMPONENTS = 120
REST_WEIGHT = 0.2
GPA_ROUNDS = 3
INPUTS = ('landmarks', 'landmarks2d', 'identity', 'identity+landmarks', 'identity+landmarks2d')
LEARNERS = ('ridge', 'kernel', 'mlp')
KERNEL_GAMMAS = (0.25, 0.5, 1.0, 2.0)          # Gaussian kernel width (per standardised feature)
KERNEL_LAMBDAS = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0)
MLP_HIDDEN, MLP_EPOCHS, MLP_RATE, MLP_SEED = 64, 200, 3e-3, 0
MLP_DECAY = (0.1, 0.3, 1.0, 3.0)
MLP_OUT = 60                                   # coefficients the MLP predicts
DUPLICATE_MM = 1.0                             # sculpts closer than this (face RMS) to another person's or the base
                                               # head are generic (the nearest two different players are ~4 mm apart)


def split_players(players, fixed_test=FIXED_TEST) -> dict:
    """{player: 'train' | 'val' | 'test'}: SPLIT of the players (rounded), taken in a fixed order (a hash of each
    name), so the split depends only on which players there are, never on their order; the fixed_test players are
    always in test (they count toward its share)."""
    names = sorted(set(players))
    order = sorted(names, key=lambda n: hashlib.sha256(f'{SPLIT_SEED}:{n}'.encode()).hexdigest())
    n_test, n_val = round(SPLIT[2] * len(names)), round(SPLIT[1] * len(names))
    fixed = [p for p in order if p in fixed_test]
    rest = [p for p in order if p not in fixed_test]
    test = set(fixed + rest[:max(0, n_test - len(fixed))])
    val = set([p for p in rest if p not in test][:n_val])
    return {p: 'test' if p in test else 'val' if p in val else 'train' for p in names}


def read_sculpt(romfs: Path, name: str) -> np.ndarray:
    """(3861, 3) feet: a player's sculpted head positions (per-player .1.MOD, BASE_HEAD's layout and order)."""
    from .gamehead import chunks
    path = Path(romfs) / 'AND' / 'CHARACTERS' / 'HEADS' / name / f'{name}_HEAD.1.MOD'
    n, raw = chunks(path.read_bytes())['VOID_VBO']
    if n != N_VERTS:
        raise ValueError(f'{path}: {n} vertices, expected {N_VERTS}')
    return np.frombuffer(raw[:N_VERTS * 8], '<f2').reshape(-1, 4)[:, :3].astype(np.float64)


def align_head(pos_ft, base_ft, w) -> np.ndarray:
    """A head moved onto the base head by the weighted similarity over the vertices w covers (all vertices move)."""
    from .correspond import similarity
    m = len(w)
    s, r, t = similarity(pos_ft[:m], base_ft[:m], w)
    return s * pos_ft @ r.T + t


def pca_weights(fit_w, n_verts) -> np.ndarray:
    """(n_verts,) the shape space's vertex weights: fit_w (head01), REST_WEIGHT x its median elsewhere."""
    w = np.zeros(n_verts)
    w[:len(fit_w)] = fit_w
    floor = REST_WEIGHT * np.median(fit_w[fit_w > 0])
    return np.maximum(w, floor)


@dataclass
class HeadModel:
    face_mean: np.ndarray        # (468, 3) the dataset's mean face (head frame)
    face_w: np.ndarray           # (468,) pose weights of the face points
    score_names: tuple           # expression score names, in feature order
    x_mean: np.ndarray           # (F,) feature standardisation
    x_scale: np.ndarray
    y_mean: np.ndarray           # (K,)
    head_mean: np.ndarray        # (V, 3) feet, base-head frame
    comps: np.ndarray            # (K, V, 3) feet per unit coefficient
    alpha: float                 # the learner's regularisation (ridge alpha, kernel lambda, MLP weight decay)
    inputs: str = 'landmarks'    # one of INPUTS
    learner: str = 'ridge'       # one of LEARNERS
    embedder: str = 'sface'      # the identity features it reads (identity.features: 'arcface', 'sface', ...)
    params: dict = field(default_factory=dict)   # the learner's arrays (see _regress)
    split: dict = field(default_factory=dict)


def _scores_vec(scores, names):
    if isinstance(scores, dict):
        return np.array([float(scores.get(n, 0.0)) for n in names])
    v = np.asarray(scores, float).ravel()
    if len(v) != len(names):
        raise ValueError(f'expected {len(names)} expression scores, got {len(v)}')
    return v


def _head_frame(points):
    p = np.asarray(points, float)
    if p.ndim != 2 or p.shape[0] < N_FACE or p.shape[1] != 3:
        raise ValueError(f'expected (478, 3) face points, got {p.shape}')
    if not np.isfinite(p[:N_FACE]).all():
        raise ValueError('face points contain NaN or infinity')
    return p[:N_FACE] * np.array([1.0, -1.0, -1.0])


def _aligned_face(q, face_mean, face_w):
    s, r, t = pose(face_mean, q, face_w, DEPTH)
    return (q - t) @ r / s, r


def features(points, scores, face_mean, face_w, score_names, depth=True) -> np.ndarray:
    """(F,) photo features: pose-normalised points minus the mean face (mm; x, y and with depth also z), expression
    scores, rotation (deg)."""
    from scipy.spatial.transform import Rotation
    al, r = _aligned_face(_head_frame(points), face_mean, face_w)
    rv = Rotation.from_matrix(r).as_rotvec(degrees=True)
    d = (al - face_mean) * FT
    return np.concatenate([(d if depth else d[:, :2]).ravel(), _scores_vec(scores, score_names), rv])


def face_yaw(points, model: HeadModel) -> float:
    """The face's turn in the picture, degrees (+ = toward the picture's right)."""
    return yaw_deg(_aligned_face(_head_frame(points), model.face_mean, model.face_w)[1])


def front_points(points, model: HeadModel) -> np.ndarray:
    """(468, 3) feet: the picture's face points turned to the front (y up), on the model's mean face."""
    return _aligned_face(_head_frame(points), model.face_mean, model.face_w)[0]


def mean_face(points, face_w, start=None, rounds=GPA_ROUNDS) -> np.ndarray:
    """Generalised Procrustes mean of many faces' 468 points (head frame), starting from `start` (its size kept)."""
    qs = [_head_frame(p) for p in points]
    mean = np.asarray(start, float) if start is not None else qs[0]
    for _ in range(rounds):
        mean = np.mean([_aligned_face(q, mean, face_w)[0] for q in qs], 0)
    return mean


def shape_space(heads, w, max_components=MAX_COMPONENTS):
    """(mean (V, 3), comps (K, V, 3), singular values): weighted principal components of heads (n, V, 3)."""
    heads = np.asarray(heads, float)
    mean = heads.mean(0)
    sw = np.sqrt(w)[None, :, None]
    x = ((heads - mean) * sw).reshape(len(heads), -1)
    _, sv, vt = np.linalg.svd(x, full_matrices=False)
    k = min(max_components, len(heads) - 1)
    comps = vt[:k].reshape(k, *heads.shape[1:]) / sw[0]
    return mean, comps, sv[:k]


def coefficients(heads, mean, comps, w):
    """(n, K) shape coefficients of heads (projection in the weighted metric; the components are orthonormal there)."""
    sw = np.sqrt(w)[None, :, None]
    x = ((np.asarray(heads, float) - mean) * sw).reshape(len(heads), -1)
    return x @ (comps * sw).reshape(len(comps), -1).T


def _standardise(x, sw):
    """(x_mean, x_scale): weighted mean and spread of each feature (spread 1 where a feature does not vary)."""
    wn = sw / sw.sum()
    x_mean = wn @ x
    x_scale = np.sqrt(wn @ (x - x_mean) ** 2)
    x_scale[x_scale < 1e-9] = 1.0
    return x_mean, x_scale


def _kernel(a, b, gamma):
    """Gaussian kernel between rows of standardised features: exp(-gamma |a - b|^2 / F)."""
    d2 = (a * a).sum(1)[:, None] + (b * b).sum(1)[None] - 2 * a @ b.T
    return np.exp(-gamma * np.maximum(d2, 0) / a.shape[1])


def _grid(learner, alphas):
    """[(regularisation, extra)] tried for a learner (extra: the kernel's gamma)."""
    if learner == 'ridge':
        return [(float(a), None) for a in alphas]
    if learner == 'kernel':
        return [(lam, g) for g in KERNEL_GAMMAS for lam in KERNEL_LAMBDAS]
    if learner == 'mlp':
        return [(d, None) for d in MLP_DECAY]
    raise ValueError(f'learner must be one of {LEARNERS}, got {learner!r}')


def _fit(learner, xs, yc, sw, grid):
    """[(regularisation, extra, params)]: the learner fitted on standardised features xs (n, F) to centred
    coefficients yc (n, K), sample weights sw (n,), once per grid entry."""
    out = []
    if learner == 'ridge':
        r = np.sqrt(sw)[:, None]
        u, s, vt = np.linalg.svd(xs * r, full_matrices=False)
        uty = u.T @ (yc * r)
        return [(a, e, {'coef': vt.T @ ((s / (s ** 2 + a))[:, None] * uty)}) for a, e in grid]
    if learner == 'kernel':
        # weighted kernel ridge: (K + lambda W^-1) dual = y, W = sw / mean(sw); with D = W^1/2,
        # dual = D (D K D + lambda I)^-1 D y, one eigendecomposition of D K D per gamma
        d = np.sqrt(sw / sw.mean())
        eig = {}
        for lam, g in grid:
            if g not in eig:
                vals, vecs = np.linalg.eigh(d[:, None] * _kernel(xs, xs, g) * d[None])
                eig[g] = (vals, vecs, vecs.T @ (d[:, None] * yc))
            vals, vecs, qty = eig[g]
            dual = d[:, None] * (vecs @ (qty / (vals + lam)[:, None]))
            out.append((lam, g, {'anchors': xs, 'dual': dual, 'gamma': np.array(g)}))
        return out
    for decay, e in grid:
        out.append((decay, e, _fit_mlp(xs, yc[:, :MLP_OUT], sw, decay)))
    return out


def _fit_mlp(xs, yc, sw, decay):
    """One hidden tanh layer, full-batch Adam on the weighted squared coefficient error, L2 weight decay."""
    g = np.random.default_rng(MLP_SEED)
    f = xs.shape[1]
    scale = float(yc.std()) or 1.0
    t = yc / scale
    wn = (sw / sw.sum())[:, None]
    ps = [g.normal(0, 1 / np.sqrt(f), (f, MLP_HIDDEN)), np.zeros(MLP_HIDDEN),
          g.normal(0, 1 / np.sqrt(MLP_HIDDEN), (MLP_HIDDEN, yc.shape[1])), np.zeros(yc.shape[1])]
    m1 = [np.zeros_like(p) for p in ps]
    m2 = [np.zeros_like(p) for p in ps]
    for ep in range(1, MLP_EPOCHS + 1):
        w1, b1, w2, b2 = ps
        h = np.tanh(xs @ w1 + b1)
        d = (h @ w2 + b2 - t) * wn
        dh = d @ w2.T * (1 - h ** 2)
        grads = [xs.T @ dh + decay * w1, dh.sum(0), h.T @ d + decay * w2, d.sum(0)]
        for k, gr in enumerate(grads):
            m1[k] = 0.9 * m1[k] + 0.1 * gr
            m2[k] = 0.999 * m2[k] + 0.001 * gr ** 2
            ps[k] = ps[k] - MLP_RATE * (m1[k] / (1 - 0.9 ** ep)) / (np.sqrt(m2[k] / (1 - 0.999 ** ep)) + 1e-8)
    w1, b1, w2, b2 = ps
    return {'w1': w1, 'b1': b1, 'w2': w2 * scale, 'b2': b2 * scale}


def _regress(learner, params, xs) -> np.ndarray:
    """(n, K) centred coefficients predicted from standardised features xs (n, F)."""
    if learner == 'ridge':
        return xs @ params['coef']
    if learner == 'kernel':
        return _kernel(xs, params['anchors'], float(params['gamma'])) @ params['dual']
    if learner == 'mlp':
        return np.tanh(xs @ params['w1'] + params['b1']) @ params['w2'] + params['b2']
    raise ValueError(f'unknown learner {learner!r}')


def _truncate(learner, params, k) -> dict:
    """The learner's arrays kept for the first k coefficients."""
    out = dict(params)
    key = {'ridge': 'coef', 'kernel': 'dual', 'mlp': 'w2'}[learner]
    out[key] = params[key][:, :k]
    if learner == 'mlp':
        out['b2'] = params['b2'][:k]
    return out


def _truncation_errors(y_pred, d_true, comps, eval_w):
    """(n, K) weighted RMS vertex error (mm) of each prediction using its first k + 1 coefficients."""
    ew = (eval_w / eval_w.sum())[None, :, None]
    c = comps.reshape(len(comps), -1)
    cw = (comps * ew).reshape(len(comps), -1)
    g = cw @ c.T                                                 # (K, K)
    b = d_true.reshape(len(d_true), -1) @ cw.T                   # (n, K)
    dd = (d_true ** 2 * ew).reshape(len(d_true), -1).sum(1)
    k = y_pred.shape[1]
    lin = np.cumsum(y_pred * b[:, :k], 1)                        # prefix sums: first 1, 2, ... k coefficients
    quad = (y_pred[:, :, None] * g[:k, :k] * y_pred[:, None, :]).cumsum(1).cumsum(2)[:, np.arange(k), np.arange(k)]
    out = dd[:, None] - 2 * lin + quad
    return np.sqrt(np.maximum(out, 0)) * FT


def _per_player_mean(vals, players):
    groups = {}
    for v, p in zip(vals, players):
        groups.setdefault(p, []).append(v)
    return float(np.mean([np.mean(g, 0) for g in groups.values()], 0)) if np.ndim(vals) == 1 else \
        np.mean([np.mean(g, 0) for g in groups.values()], 0)


def _uses(inputs, part):
    if inputs not in INPUTS:
        raise ValueError(f'inputs must be one of {INPUTS}, got {inputs!r}')
    return part in inputs.split('+')


def input_vector(inputs, points, scores, embedding, face_mean, face_w, score_names) -> np.ndarray:
    """(F,) the predictor's input for one picture: the identity features (embedding) and/or the landmark
    features (features(); 'landmarks2d' without depth)."""
    parts = []
    if _uses(inputs, 'identity'):
        if embedding is None:
            raise ValueError('this head model reads identity features: an embedding is needed')
        parts.append(np.asarray(embedding, float).ravel())
    for part, depth in (('landmarks', True), ('landmarks2d', False)):
        if _uses(inputs, part):
            parts.append(features(points, scores, face_mean, face_w, score_names, depth))
    return np.concatenate(parts)


def duplicate_sculpts(heads: dict, eval_w, base, person=None, tol_mm=DUPLICATE_MM) -> dict:
    """{name: (nearest name or 'base head', face RMS mm)}: the sculpts that are not likenesses, those within tol_mm
    (eval_w-weighted RMS, mm) of the base head or of another person's sculpt. heads {name: (V, 3) feet, aligned to
    the base head}; person {name: id}: sculpts of one person (era copies of one player) are not compared with each
    other (default: each name its own person)."""
    names = sorted(heads)
    if not names:
        return {}
    person = person or {}
    who = [person.get(n, n) for n in names]
    ew = np.zeros(N_VERTS)
    w = np.asarray(eval_w, float)
    ew[:len(w)] = w / w.sum()
    sw = np.sqrt(ew)[None, :, None]
    x = (np.array([heads[n] for n in names]) * sw).reshape(len(names), -1) * FT
    b = (np.asarray(base, float)[None] * sw).reshape(1, -1) * FT
    sq = (x * x).sum(1)
    d = np.sqrt(np.maximum(sq[:, None] + sq[None] - 2 * x @ x.T, 0))
    same = np.array(who)[:, None] == np.array(who)[None]
    d[same] = np.inf
    db = np.sqrt(np.maximum(((x - b) ** 2).sum(1), 0))
    out = {}
    for i, n in enumerate(names):
        j = int(np.argmin(d[i]))
        if db[i] < tol_mm and db[i] <= d[i, j]:
            out[n] = ('base head', float(db[i]))
        elif d[i, j] < tol_mm:
            out[n] = (names[j], float(d[i, j]))
    return out


def train(points, scores, score_names, players, heads: dict, split: dict, *, face_w, head_w, eval_w=None,
          shape_heads=None, face_start=None, embeddings=None, inputs=None, learners=('ridge',),
          average=(False,), alphas=ALPHAS, max_components=MAX_COMPONENTS, fit_rows=None, eval_rows=None,
          eval_average=False):
    """(HeadModel, report). points (N, 478, 3) MediaPipe pixels, scores (N, S) in score_names order, players (N,),
    heads {player: (V, 3) feet, aligned to the base head}, split {player: 'train' | 'val' | 'test'}. head_w (V,): the
    shape space's vertex weights; eval_w (V,): the error the choices are made on (default head_w); shape_heads
    (n, V, 3): the heads the shape space is made of (default: the training players' heads; never pass test heads).
    embeddings (N, F): identity features of each picture (identity.features; the caller sets model.embedder).
    Candidates tried on the validation players: each of `inputs` (default ('landmarks',) without embeddings, else
    ('identity', 'identity+landmarks')); each of `learners` (LEARNERS) over its grid; for each value of `average`, the
    training cards as they are (False, each weighted 1 / the player's count) or one row per player holding the mean of
    his cards' inputs (True); then the number of components. The best is refitted on training + validation players.
    Test players are never used.
    Several pictures per player (Task T4): fit_rows (N,) bool, the rows the learner fits on and the mean face is made
    of (default every row); eval_rows (N,) bool, the validation rows the choices are scored on (default every row);
    eval_average: each validation player scored once, on the mean input of his eval rows (as predict_mean), instead
    of each row on its own (his rows' mean error)."""
    points, scores, players = np.asarray(points, float), np.asarray(scores, float), np.asarray(players)
    n_rows = len(players)
    fit = np.ones(n_rows, bool) if fit_rows is None else np.asarray(fit_rows, bool)
    ev = np.ones(n_rows, bool) if eval_rows is None else np.asarray(eval_rows, bool)
    eval_w = head_w if eval_w is None else eval_w
    if inputs is None:
        inputs = ('landmarks',) if embeddings is None else ('identity', 'identity+landmarks')
    emb = None if embeddings is None else np.asarray(embeddings, float)
    if emb is None and any(_uses(i, 'identity') for i in inputs):
        raise ValueError('identity inputs need embeddings')
    role = np.array([split[p] for p in players])
    if shape_heads is None:
        shape_heads = [heads[p] for p in sorted(set(players[role == 'train']))]
    else:
        shape_heads = list(shape_heads) + [heads[p] for p in sorted(set(players[role == 'train']))]
    head_mean, comps, sv = shape_space(np.array(shape_heads), head_w, max_components)

    face_mean = mean_face(points[(role != 'test') & fit], face_w, face_start)
    land = {}
    for part, depth in (('landmarks', True), ('landmarks2d', False)):
        if any(_uses(i, part) for i in inputs):
            land[part] = np.array([features(p, s, face_mean, face_w, score_names, depth)
                                   for p, s in zip(points, scores)])

    def design(inp):
        return np.hstack([emb if part == 'identity' else land[part] for part in inp.split('+')])

    true = np.array([heads[p] for p in players])
    y = coefficients(true, head_mean, comps, head_w)
    count = collections.Counter(players[fit])
    sw = np.array([1.0 / max(count[p], 1) for p in players])

    def rows(x, mask, avg):
        """(inputs, coefficients, weights) of the masked cards, or with avg one row per player (mean input)."""
        if not avg:
            return x[mask], y[mask], sw[mask]
        sel = [mask & (players == p) for p in sorted(set(players[mask]))]
        return np.array([x[m].mean(0) for m in sel]), np.array([y[m][0] for m in sel]), np.ones(len(sel))

    def fitted(x, mask, avg, learner, grid):
        xt, yt, wt = rows(x, mask, avg)
        xm, xsc = _standardise(xt, wt)
        y0 = (wt / wt.sum()) @ yt
        return xm, xsc, y0, _fit(learner, (xt - xm) / xsc, yt - y0, wt, grid)

    tr, va = (role == 'train') & fit, (role == 'val') & fit
    vs = (role == 'val') & ev                                        # the validation rows scored
    val_players = sorted(set(players[vs]))
    if eval_average:                                                 # one mean input per validation player
        val_groups = [np.flatnonzero(vs & (players == p)) for p in val_players]
        val_true = np.array([true[g[0]] for g in val_groups])
        val_who = np.array(val_players)
    else:
        val_true, val_who = true[vs], players[vs]

    def val_inputs(x):
        return np.array([x[g].mean(0) for g in val_groups]) if eval_average else x[vs]

    curve = []                                                       # shape space held out: val heads' own error
    if val_players:
        vh = np.array([heads[p] for p in val_players])
        rec = _truncation_errors(coefficients(vh, head_mean, comps, head_w), vh - head_mean, comps, eval_w)
        curve = [(k + 1, float(e)) for k, e in enumerate(rec.mean(0))]
    tried = []
    for inp in inputs:
        x = design(inp)
        xv = val_inputs(x)
        for avg in average:
            for learner in learners:
                xm, xsc, y0, fits = fitted(x, tr, avg, learner, _grid(learner, alphas))
                for reg, extra, params in fits:
                    yp = _regress(learner, params, (xv - xm) / xsc)
                    yp = yp + y0[:yp.shape[1]]
                    err = _per_player_mean(_truncation_errors(yp, val_true - head_mean, comps, eval_w), val_who)
                    k = int(np.argmin(err))
                    tried.append({'inputs': inp, 'average': bool(avg), 'learner': learner, 'alpha': reg,
                                  'gamma': extra, 'components': k + 1, 'val_error_mm': float(err[k])})
    best = min(tried, key=lambda t: t['val_error_mm'])
    inp, avg, learner, k = best['inputs'], best['average'], best['learner'], best['components']
    xm, xsc, y0, ((reg, _, params),) = fitted(design(inp), tr | va, avg, learner, [(best['alpha'], best['gamma'])])
    model = HeadModel(face_mean=face_mean, face_w=np.asarray(face_w, float), score_names=tuple(score_names),
                      x_mean=xm, x_scale=xsc, y_mean=y0[:k], head_mean=head_mean, comps=comps[:k], alpha=reg,
                      inputs=inp, learner=learner, params=_truncate(learner, params, k), split=dict(split))
    mean_err = _per_player_mean(_truncation_errors(np.zeros((len(val_true), 1)), val_true - head_mean, comps[:1],
                                                   eval_w)[:, 0], val_who) if len(val_true) else None
    report = {'inputs': inp, 'learner': learner, 'average': avg, 'alpha': reg, 'gamma': best['gamma'],
              'components': k, 'shape_heads': len(shape_heads), 'singular_values': sv.tolist(),
              'shape_space_curve': curve, 'val_error_mm': best['val_error_mm'], 'val_mean_head_mm': mean_err,
              'eval_average': bool(eval_average), 'tried': sorted(tried, key=lambda t: t['val_error_mm']),
              'samples': {r: int(((role == r) & fit).sum()) for r in ('train', 'val', 'test')},
              'val_rows_scored': int(vs.sum()),
              'players': {r: len(set(players[role == r])) for r in ('train', 'val', 'test')}}
    return model, report


def uses_picture(model: HeadModel) -> bool:
    """True when the model reads identity features, which come from the picture itself."""
    return _uses(model.inputs, 'identity')


def predict_coefs(model: HeadModel, points, scores, embedding=None) -> np.ndarray:
    """(K,) the predicted shape coefficients. scores: dict by name or a vector in model order; embedding: the
    picture's identity features (identity.embed), needed when uses_picture(model)."""
    x = input_vector(model.inputs, points, scores, embedding, model.face_mean, model.face_w, model.score_names)
    return _regress(model.learner, model.params, ((x - model.x_mean) / model.x_scale)[None])[0] + model.y_mean


def predict(model: HeadModel, points, scores, embedding=None) -> np.ndarray:
    """(V, 3) feet, base-head frame: the predicted neutral head (predict_coefs' arguments)."""
    return model.head_mean + np.tensordot(predict_coefs(model, points, scores, embedding), model.comps, axes=1)


def predict_mean(model: HeadModel, pictures) -> np.ndarray:
    """(V, 3) feet, base-head frame: the neutral head predicted from the mean input (input_vector) of several
    pictures of one person, each (points, scores, embedding) as predict takes them. One picture: predict's head."""
    if not len(pictures):
        raise ValueError('predict_mean needs at least one picture')
    x = np.mean([input_vector(model.inputs, p, s, e, model.face_mean, model.face_w, model.score_names)
                 for p, s, e in pictures], 0)
    y = _regress(model.learner, model.params, ((x - model.x_mean) / model.x_scale)[None])[0] + model.y_mean
    return model.head_mean + np.tensordot(y, model.comps, axes=1)


_SAVED = ('face_mean', 'face_w', 'x_mean', 'x_scale', 'y_mean', 'head_mean')


def save_headmodel(model: HeadModel, path: Path = None):
    path = Path(HEADMODEL if path is None else path)
    path.parent.mkdir(parents=True, exist_ok=True)
    names = sorted(model.split)
    np.savez_compressed(path, **{k: getattr(model, k) for k in _SAVED}, score_names=np.array(model.score_names),
                        comps=model.comps.astype(np.float32), alpha=model.alpha, inputs=np.array(model.inputs),
                        embedder=np.array(model.embedder),
                        learner=np.array(model.learner), **{f'param_{k}': v for k, v in model.params.items()},
                        split_names=np.array(names, dtype=str),
                        split_roles=np.array([model.split[n] for n in names], dtype=str))


_loaded = {}


def model_path() -> Path:
    """The model file load_headmodel() reads by default: HEADMODEL, or HEADMODEL_SHEAP when the environment variable
    MODEL_ENV is 'sheap'. ValueError (one line) for any other value."""
    choice = os.environ.get(MODEL_ENV, '').strip().lower()
    if choice not in MODEL_CHOICES:
        raise ValueError(f'{MODEL_ENV} must be "default" or "sheap", not {choice!r}')
    return HEADMODEL_SHEAP if choice == 'sheap' else HEADMODEL     # read when called (tests patch the paths)


def load_headmodel(path: Path = None) -> HeadModel:
    """The trained model (default model_path(); cached while the file is unchanged). FileNotFoundError when
    missing."""
    path = Path(model_path() if path is None else path)
    if not path.is_file():
        raise FileNotFoundError(f'head model missing: {path} (make it with tools\\train_headmodel.py)')
    st = path.stat()
    key = (str(path.resolve()), st.st_size, st.st_mtime_ns)
    if key not in _loaded:
        with np.load(path) as z:
            params = {k[len('param_'):]: z[k] for k in z.files if k.startswith('param_')}
            if 'coef' in z.files:                       # a model saved before the learner was a choice
                params['coef'] = z['coef']
            _loaded[key] = HeadModel(
                **{k: z[k] for k in _SAVED}, score_names=tuple(str(n) for n in z['score_names']),
                comps=z['comps'].astype(np.float64), alpha=float(z['alpha']),
                inputs=str(z['inputs']) if 'inputs' in z.files else 'landmarks',
                learner=str(z['learner']) if 'learner' in z.files else 'ridge', params=params,
                embedder=str(z['embedder']) if 'embedder' in z.files else 'sface',
                split=dict(zip((str(n) for n in z['split_names']), (str(r) for r in z['split_roles']))))
    return _loaded[key]


def predict_head(points, scores, image_wh, model: HeadModel = None, *, rgb=None, shape=None) -> np.ndarray:
    """(3861, 3) feet, base-head frame: the neutral head predicted from a picture's face points (MediaPipe pixels of
    an undistorted picture), expression scores (dict) and, for a model that reads identity features
    (uses_picture), the picture itself (rgb: (H, W, 3) uint8; ValueError without it). image_wh is kept for the
    caller's log; the prediction is size-free. model: default load_headmodel(). shape: headshape.HeadShape, makes the
    cautious prediction this person's (headshape.refine); None = the plain prediction."""
    model = model or load_headmodel()
    embedding = None
    if uses_picture(model):
        if rgb is None:
            raise ValueError('this head model reads the face from the picture itself: pass rgb')
        from .identity import features
        embedding = features(rgb, points, model.embedder)
    if shape is None:
        return predict(model, points, scores, embedding)
    from .headshape import refine
    coefs = refine(predict_coefs(model, points, scores, embedding), front_points(points, model), scores,
                   face_yaw(points, model), shape)
    return model.head_mean + np.tensordot(coefs, model.comps, axes=1)
