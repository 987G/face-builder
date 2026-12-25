"""Picture -> the real player in the game whose face looks most like it, and the editor fit of his sculpted head.

The head predictor (headmodel) averages toward the mean head, so its faces come out bland. This route picks ONE real
head instead: face recognition is good at telling people apart (ArcFace finds the same player's other picture first
93 % of the time), so the players whose faces it rates most alike are likely to look alike, and the game holds a
sculpted head for each of them.

Gallery (data\\lookalike_gallery.npz, gitignored, made by tools\\make_lookalike_gallery.py from the head predictor's
caches): every player of the head predictor's dataset that has a likeness sculpt (the predictor's split; generic heads
shared by several players are not in it), with his official headshot's identity features (ArcFace 512, SFace 128;
identity.embed), the MediaPipe points of the sculpt itself (fit.surface_points of the sculpt aligned to the base head,
mm), the point weights and expression directions of the shape matcher (shapefit; FaceReference) and a bias.

Choice (rank):
1. identity: cos(ArcFace) + SFACE_WEIGHT x cos(SFace) between the photo and every gallery headshot; the TOP_K most
   alike are the candidates;
2. geometry: each candidate's sculpt points, plus the bias and the photo's expression (FaceReference's directions x
   the photo's expression scores, so a smile is not read as a wide mouth), are posed onto the photo's face points
   (fit.pose, depth counted DEPTH) and the misfit in the picture plane is measured (weighted RMS mm; the shape
   matcher's weights: facing, the points that vary most between faces and the forehead count less, and the points an
   expression moves count 1 - its score). The bias is the average misfit of the training players' own sculpts on their
   own headshots (MediaPipe's face is not the head's surface), so an average face fits an average sculpt;
3. score = identity - GEOMETRY_WEIGHT x geometry mm; the highest wins. On the predictor's validation players (face
   error of the chosen player's sculpt against the player's own; Task L report) more geometry was always better:
   geometry alone within the top 10 by identity gave 6.26 mm, identity alone 6.59 mm, and any finite weight lay
   between. So GEOMETRY_WEIGHT is infinite (the candidate whose proportions fit best wins) and TOP_K stays at 10:
   30 candidates gave 6.15 mm, but more candidates trade the face recognition's likeness for a millimetre score that
   stays far above the mean head's (4.93 mm) either way.
Identity features (`features`): 'arcface+sface' (default) as above, or 'sface' (SFace alone: its cosine is the
identity). ArcFace's model (insightface's glintr100) is for non-commercial research only, SFace's is Apache-2.0; when
the ArcFace model file (or onnxruntime) is missing, choose() falls back to 'sface' and says so in one line on stderr.
exclude_self drops gallery players whose cosine (ArcFace's, or SFace's with features='sface') to the photo is SELF_COS or more (the photo is that player's
own headshot), for evaluations; in normal use the closest match may of course be the photo's own player.

Head: densefit.fit_editor of the chosen player's sculpt (about 15 s), kept in data\\lookalike_fits.json (gitignored) by
sculpt, body and preset choice, so a player is fitted once; an entry made by other fitting code or from a changed
sculpt file is fitted again.
"""
import hashlib
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .shapefit import DEPTH, MAX_YAW_DEG, expression_weights, group_scores, yaw_deg

DATA = Path(__file__).resolve().parent / 'data'
GALLERY = DATA / 'lookalike_gallery.npz'
FITS = DATA / 'lookalike_fits.json'
FT = 304.8
N_FACE = 468
TOP_K = 10               # candidates by identity
SFACE_WEIGHT = 0.5       # SFace's cosine counts this much beside ArcFace's
GEOMETRY_WEIGHT = math.inf   # identity similarity worth one mm of geometry misfit (inf: geometry decides)
SELF_COS = 0.9           # ArcFace cosine from which a gallery headshot is the photo itself (same player, other
                         # pictures: about 0.6)
FEATURES = ('arcface+sface', 'sface')   # identity features of the choice; the first is the default
SHOW = 5                 # candidates listed in meta.json
BIAS_ROUNDS = 2
_FIT_SOURCES = ('densefit.py', 'editormodel.py', 'shapefit.py', 'appearance.py', 'headmodel.py', 'gamehead.py')


@dataclass
class Gallery:
    names: np.ndarray        # (N,) head folder names (romfs AND\CHARACTERS\HEADS\<name>)
    mlb_id: np.ndarray       # (N,) MLB ids
    full_name: np.ndarray    # (N,) the players' names
    role: np.ndarray         # (N,) 'train' | 'val' | 'test': the head predictor's split (for evaluations)
    arcface: np.ndarray      # (N, 512) unit identity features of the headshots
    sface: np.ndarray        # (N, 128)
    surface: np.ndarray      # (N, 468, 3) mm: each sculpt's MediaPipe-matched surface points (sculpt aligned to the
                             # base head)
    point_w: np.ndarray      # (468,) geometry weights before the expression
    expr: np.ndarray         # (G, 468, 3) mm per unit expression group score
    expr_groups: tuple       # shapefit.EXPRESSIONS names in expr's order
    bias: np.ndarray         # (468, 3) mm: average photo points minus (sculpt + expression), training players


@dataclass(frozen=True)
class Candidate:
    index: int
    name: str
    mlb_id: str
    full_name: str
    arcface: float           # cosine (nan when the choice used SFace alone)
    sface: float             # cosine
    identity: float          # arcface + SFACE_WEIGHT x sface
    geometry_mm: float       # misfit of his sculpt's face proportions to the photo's
    score: float             # identity - GEOMETRY_WEIGHT x geometry_mm (- geometry_mm when the weight is infinite)


@dataclass
class Choice:
    chosen: Candidate
    candidates: list         # the TOP_K candidates, best score first
    excluded: list = field(default_factory=list)    # gallery players taken to be the photo itself
    yaw_deg: float = 0.0
    why: str = ''
    features: str = FEATURES[0]                     # the identity features used

    def meta(self) -> dict:
        """The choice for meta.json: the chosen player, the first SHOW candidates with their scores, and why."""
        def row(c):
            return {'name': c.full_name, 'mlb_id': c.mlb_id, 'head': c.name, 'identity': round(c.identity, 3),
                    'arcface': None if math.isnan(c.arcface) else round(c.arcface, 3), 'sface': round(c.sface, 3),
                    'geometry_mm': round(c.geometry_mm, 2), 'score': round(c.score, 3)}
        return {'chosen': row(self.chosen), 'candidates': [row(c) for c in self.candidates[:SHOW]],
                'excluded_as_the_photo_itself': list(self.excluded), 'identity_features': self.features,
                'why': self.why}


# ---- gallery file ---------------------------------------------------------------------------------------------------

_ARRAYS = ('names', 'mlb_id', 'full_name', 'role', 'arcface', 'sface', 'surface', 'point_w', 'expr', 'bias')


def save_gallery(g: Gallery, path: Path = None):
    path = Path(GALLERY if path is None else path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + '.tmp.npz')
    np.savez_compressed(tmp, **{k: getattr(g, k) for k in _ARRAYS}, expr_groups=np.array(g.expr_groups))
    os.replace(tmp, path)


_loaded = {}


def load_gallery(path: Path = None) -> Gallery:
    """The gallery (default GALLERY; cached while the file is unchanged). FileNotFoundError when missing."""
    path = Path(GALLERY if path is None else path)
    if not path.is_file():
        raise FileNotFoundError(f'lookalike gallery missing: {path} (make it with tools\\make_lookalike_gallery.py)')
    st = path.stat()
    key = (str(path.resolve()), st.st_size, st.st_mtime_ns)
    if key not in _loaded:
        with np.load(path, allow_pickle=False) as z:
            arrays = {k: z[k] for k in _ARRAYS}
            for k in ('arcface', 'sface', 'surface', 'point_w', 'expr', 'bias'):
                arrays[k] = arrays[k].astype(np.float64)
            for k in ('names', 'mlb_id', 'full_name', 'role'):
                arrays[k] = arrays[k].astype(str)
            _loaded[key] = Gallery(**arrays, expr_groups=tuple(str(x) for x in z['expr_groups']))
    return _loaded[key]


# ---- geometry -------------------------------------------------------------------------------------------------------

def _head_frame(points) -> np.ndarray:
    p = np.asarray(points, float)
    if p.ndim != 2 or p.shape[0] < N_FACE or p.shape[1] != 3:
        raise ValueError(f'expected (478, 3) face points, got {p.shape}')
    if not np.isfinite(p[:N_FACE]).all():
        raise ValueError('face points contain NaN or infinity')
    return p[:N_FACE] * np.array([1.0, -1.0, -1.0])


def expression_offset(scores, expr, groups) -> np.ndarray:
    """(468, 3) mm: how far the photo's expression (MediaPipe scores, a dict) moves the face points."""
    gs = group_scores(scores or {})
    return np.tensordot([gs[g] for g in groups], expr, axes=1)


def photo_in_head_frame(q, model_mm, w):
    """(photo points (468, 3) mm in the model's frame, rotation): the photo's points q (head-frame pixels) posed onto
    model_mm (fit.pose, depth counted DEPTH) and moved into the model's frame."""
    from .fit import pose
    s, r, t = pose(model_mm, q, w, DEPTH)
    return (q - t) @ r / s, r


def _misfit(photo, model, wn) -> float:
    return float(np.sqrt(wn @ ((photo - model)[:, :2] ** 2).sum(1)))


def geometry_costs(points, scores, g: Gallery, idx=None) -> np.ndarray:
    """(len(idx),) mm: for each gallery player (default all), the weighted RMS misfit in the picture plane between
    the photo's face points and his sculpt's points (+ bias + the photo's expression), after posing."""
    q = _head_frame(points)
    e = expression_offset(scores, g.expr, g.expr_groups)
    pw, _ = expression_weights(scores or {})
    w = g.point_w * pw
    wn = w / w.sum()
    out = []
    for i in (range(len(g.names)) if idx is None else idx):
        m = g.surface[i] + g.bias + e
        out.append(_misfit(photo_in_head_frame(q, m, w)[0], m, wn))
    return np.array(out)


def fit_bias(points, scores, surface, point_w, expr, groups, rounds=BIAS_ROUNDS) -> np.ndarray:
    """(468, 3) mm: the average of (photo points in the head frame - sculpt points - expression) over players whose
    photos (points (n, 478, 3), scores [dict]) and sculpts (surface (n, 468, 3) mm) belong together."""
    bias = np.zeros((N_FACE, 3))
    for _ in range(rounds):
        acc = np.zeros((N_FACE, 3))
        for p, s, c in zip(points, scores, surface):
            e = expression_offset(s, expr, groups)
            pw, _ = expression_weights(s or {})
            m = c + bias + e
            photo, _ = photo_in_head_frame(_head_frame(p), m, point_w * pw)
            acc += photo - c - e
        bias = acc / len(surface)
    return bias


def face_yaw(points, g: Gallery) -> float:
    """The face's turn in the picture (degrees), posed onto the gallery's average sculpt."""
    m = g.surface.mean(0) + g.bias
    return yaw_deg(photo_in_head_frame(_head_frame(points), m, g.point_w)[1])


# ---- choice ---------------------------------------------------------------------------------------------------------

def rank(arcface, sface, points, scores, g: Gallery, *, top_k=TOP_K, sface_weight=SFACE_WEIGHT,
         geometry_weight=GEOMETRY_WEIGHT, exclude=(), exclude_self=False, features=FEATURES[0]) -> Choice:
    """The gallery player whose face looks most like the photo's (see the module notes). arcface / sface: the photo's
    identity features (identity.embed); points, scores: its face points and expression scores (dict). exclude: head
    folder names left out; exclude_self: also leave out every gallery headshot with a cosine (ArcFace's, SFace's with
    features='sface') of SELF_COS or more. geometry_weight: math.inf ranks the candidates by geometry alone, 0 by
    identity alone. features: FEATURES; with 'sface' the identity is SFace's cosine and arcface may be None."""
    if features not in FEATURES:
        raise ValueError(f'features must be one of {FEATURES}, got {features!r}')
    cs = g.sface @ np.asarray(sface, float)
    if features == 'sface':
        ca = np.full(len(cs), np.nan)
        ident = cs
    else:
        ca = g.arcface @ np.asarray(arcface, float)
        ident = ca + sface_weight * cs
    out = np.isin(g.names, list(exclude))
    excluded = []
    if exclude_self:
        own = ((cs if features == 'sface' else ca) >= SELF_COS) & ~out
        excluded = [str(n) for n in g.names[own]]
        out |= own
    order = [int(i) for i in np.argsort(-ident) if not out[i]][:top_k]
    if not order:
        raise ValueError('the lookalike gallery has no player left to choose from')
    geo = geometry_costs(points, scores, g, order) if geometry_weight else np.full(len(order), np.nan)
    cands = []
    for i, gm in zip(order, geo):
        score = (-gm if math.isinf(geometry_weight) else
                 ident[i] - (geometry_weight * gm if geometry_weight else 0.0))
        cands.append(Candidate(i, str(g.names[i]), str(g.mlb_id[i]), str(g.full_name[i]), float(ca[i]), float(cs[i]),
                               float(ident[i]), float(gm), float(score)))
    cands.sort(key=lambda c: -c.score)
    return Choice(cands[0], cands, excluded, why=_why(cands, order[0], geometry_weight), features=features)


def _why(cands, first_by_identity, geometry_weight) -> str:
    best = cands[0]
    top = next(c for c in cands if c.index == first_by_identity)
    if not geometry_weight:
        return f'{best.full_name}: the face recognition rates him most alike (similarity {best.identity:.2f})'
    if best.index == top.index:
        return (f'{best.full_name}: the face recognition rates him most alike (similarity {best.identity:.2f}), '
                f'and his face proportions fit the photo within {best.geometry_mm:.1f} mm')
    return (f'{best.full_name}: his face proportions fit the photo better ({best.geometry_mm:.1f} mm against '
            f'{top.geometry_mm:.1f} mm) than {top.full_name}, whom the face recognition rates a little more alike '
            f'({top.identity:.2f} against {best.identity:.2f})')


_fallback_said = set()


def usable_features(features: str = FEATURES[0]) -> str:
    """features, or 'sface' when it needs ArcFace and the ArcFace model (or onnxruntime) is missing; the fallback is
    said once per process in one plain line on stderr. FileNotFoundError when SFace's own model is missing."""
    import sys
    from . import identity
    if features not in FEATURES:
        raise ValueError(f'features must be one of {FEATURES}, got {features!r}')
    identity.check_model(model='sface')
    if features == 'sface':
        return features
    try:
        identity.check_model(model='arcface')
    except FileNotFoundError as e:
        if str(e) not in _fallback_said:
            _fallback_said.add(str(e))
            print(f'face scan: {e}; the lookalike is chosen with SFace alone', file=sys.stderr)
        return 'sface'
    return features


def choose(rgb, points, scores, g: Gallery = None, *, exclude_self=False, features=FEATURES[0], **kw) -> Choice:
    """rank() for a picture: reads its identity features (usable_features: ArcFace and SFace, or SFace alone) and
    checks its turn first (BadPicture when turned further than shapefit.MAX_YAW_DEG)."""
    from . import identity
    from .errors import BadPicture
    g = load_gallery() if g is None else g
    features = usable_features(features)
    yaw = face_yaw(points, g)
    if abs(yaw) > MAX_YAW_DEG:
        raise BadPicture('the face is turned too far to the side')
    arc = None if features == 'sface' else identity.embed(rgb, points, 'arcface')
    c = rank(arc, identity.embed(rgb, points, 'sface'), points, scores, g, exclude_self=exclude_self,
             features=features, **kw)
    c.yaw_deg = yaw
    return c


# ---- the chosen player's head ---------------------------------------------------------------------------------------

def fit_version() -> str:
    """16 hex digits over the code a dense fit depends on (a cached fit made by other code is fitted again)."""
    pkg = Path(__file__).resolve().parent
    h = hashlib.sha256()
    for n in _FIT_SOURCES:
        h.update(n.encode() + b'\0' + (pkg / n).read_bytes() + b'\0')
    return h.hexdigest()[:16]


def _sculpt_path(romfs: Path, name: str) -> Path:
    return Path(romfs) / 'AND' / 'CHARACTERS' / 'HEADS' / name / f'{name}_HEAD.1.MOD'


def _read_fits(path: Path) -> dict:
    try:
        d = json.loads(Path(path).read_text(encoding='utf-8'))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def editor_fit(name: str, romfs: Path, model, head, body: str = 'male', allow_preset: bool = True, *,
               cache: Path = None):
    """shapefit.ShapeFit: densefit.fit_editor of the player's sculpted head (headmodel.read_sculpt), from the cache
    when it holds a fit of the same sculpt file made by the same fitting code (fit_version)."""
    from .densefit import fit_editor
    from .headmodel import read_sculpt
    from .shapefit import ShapeFit
    cache = Path(FITS if cache is None else cache)
    st = _sculpt_path(romfs, name).stat()
    key = f'{name}|{body}|{"preset" if allow_preset else "nopreset"}'
    stamp = {'version': fit_version(), 'sculpt': f'{st.st_size} {st.st_mtime_ns}'}
    got = _read_fits(cache).get(key)
    if isinstance(got, dict) and all(got.get(k) == v for k, v in stamp.items()):
        return ShapeFit(head_shape=int(got['head_shape']), values=bytes.fromhex(got['values']),
                        rms_mm=float(got['rms_mm']), yaw_deg=0.0, notes=list(got.get('notes', [])))
    fit = fit_editor(read_sculpt(romfs, name), model, body=body, allow_preset=allow_preset, head=head)
    entry = {**stamp, 'head_shape': fit.head_shape, 'values': fit.values.hex(), 'rms_mm': fit.rms_mm,
             'notes': list(fit.notes)}
    d = _read_fits(cache)                         # read again: another match may have added fits meanwhile
    d[key] = entry
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_name(f'{cache.name}.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(d, indent=0, sort_keys=True), encoding='utf-8')
    os.replace(tmp, cache)
    return fit
