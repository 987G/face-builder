"""The predicted head made this person's: its difference from the average head made as big as real people's, and its
proportions moved to the ones measured in the picture.

headmodel's regression plays safe: its heads sit only 0.4 x as far from the average head as real players' heads do, so
every face came out nearly the same (measured 2026-12-23 on 301 players the model had not seen). refine() does two
things to the predicted shape coefficients:
1. times STRENGTH;
2. the most likely head (Gaussian: the shape coefficients' covariance over the game's players) that also has the
   picture's measures: the PAIRS proportions (distances between face points over the face's width, as logarithms) and
   the HEIGHTS of the eyes' and brows' shape (one point above another, over the face's width), read from the face
   turned to the front, with the part an expression explains taken out (a smile from the proportions; a smile, a
   squint, raised or lowered brows and a blink from the heights) and put on the sculpts' scale by z-score (photos'
   spread -> sculpts' spread; at most MAX_Z). How far each one is trusted comes from how well two pictures of
   the same person agree on it (reliability); a turned face (TURN_FREE_DEG..TURN_FULL_DEG) is trusted less.
   The mouth's corners are held where the average head has them (mouth_turn): the face is meant to be blank, and 1.
   also strengthens a droop into a frown.
STRENGTH and NOISE were chosen on validation players, judged by a DIFFERENT picture of the same person: agreement of
the proportions 0.57 -> 0.68, spread 0.57 -> 0.84 of real heads'; the millimetre error to the sculpt grows (4.4 ->
4.9), which is why that error alone must not be used to choose here: it is smallest for an average head.

data\\headshape.npz (gitignored, game-derived) is made by tools\\train_headshape.py for one head model; another head
model needs its own (check)."""
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / 'data'
HEADSHAPE = DATA / 'headshape.npz'
STRENGTH = 2.25
NOISE = 1.5                         # x the picture's measured noise: how loosely the proportions are held
MAX_Z = 2.5                         # a proportion further out than this is held at this
MIN_RELIABILITY, MAX_RELIABILITY = 0.05, 0.98
TURN_FREE_DEG, TURN_FULL_DEG = 6.0, 12.0
TURN_NOISE = 3.0                    # x the noise at TURN_FULL_DEG and beyond (pictures of one person agree ~0.4, not ~0.66)
ROUNDS = 2
MOUTH_CORNERS, MOUTH_MIDDLE = (61, 291), (13, 14)
MOUTH_HOLD = 0.1                    # how far the mouth's corners may turn, in the players' spreads
WIDTH = (234, 454)                  # the face's width, what every distance is divided by
PAIRS = {'face height': (168, 152), 'jaw': (172, 397), 'chin': (149, 378), 'eye gap': (133, 362),
         'right eye': (33, 133), 'left eye': (362, 263), 'nose width': (129, 358), 'nose length': (168, 2),
         'mouth width': (61, 291), 'philtrum': (2, 0), 'right brow': (105, 159), 'left brow': (334, 386),
         'lips': (0, 17), 'temples': (127, 356), 'jaw corners': (58, 288), 'nose to chin': (4, 152),
         'brow gap': (55, 285), 'bridge': (9, 168)}
# how far the first point sits above the second, right and left side averaged
HEIGHTS = {'eye tilt': ((33, 263), (133, 362)), 'eye opening': ((159, 386), (145, 374)),
           'lid slope': ((160, 387), (158, 385)), 'inner brow': ((55, 285), (133, 362)),
           'middle brow': ((105, 334), (159, 386)), 'outer brow': ((70, 300), (33, 263)),
           'brow slope': ((46, 276), (55, 285))}
MEASURES = (*PAIRS, *HEIGHTS)
_ENDS = np.array(list(PAIRS.values()))
_ABOVE = np.array(list(HEIGHTS.values()))          # (H, 2, 2): upper / lower, right / left
EXPRESSIONS = ('smile', 'squint', 'brow up', 'brow down', 'blink')
POINTS = tuple(sorted({i for p in (WIDTH, MOUTH_CORNERS, MOUTH_MIDDLE, *PAIRS.values()) for i in p}
                      | set(_ABOVE.ravel().tolist())))


def proportions(points) -> np.ndarray:
    """(..., len(PAIRS)) logarithms of the PAIRS distances over the face's width; points (..., 468+, 2 or 3) facing
    the front (only x and y are read)."""
    p = np.asarray(points, float)[..., :2]

    def dist(a, b):
        return np.linalg.norm(p[..., a, :] - p[..., b, :], axis=-1)
    return np.log(dist(_ENDS[:, 0], _ENDS[:, 1]) / dist(*WIDTH)[..., None])


def mouth_turn(points) -> np.ndarray:
    """(...) how far the mouth's corners sit above (+) or below its middle, over the face's width (y up)."""
    p = np.asarray(points, float)[..., :2]
    up = p[..., list(MOUTH_CORNERS), 1].mean(-1) - p[..., list(MOUTH_MIDDLE), 1].mean(-1)
    return up / np.linalg.norm(p[..., WIDTH[0], :] - p[..., WIDTH[1], :], axis=-1)


def _held(points) -> np.ndarray:
    """(..., P + 1) what refine() holds: the measures, then the mouth's turn."""
    return np.concatenate([measures(points), mouth_turn(points)[..., None]], -1)


def measures(points) -> np.ndarray:
    """(..., len(MEASURES)) the proportions, then the HEIGHTS over the face's width (y up)."""
    p = np.asarray(points, float)[..., :2]
    up = (p[..., _ABOVE[:, 0], 1] - p[..., _ABOVE[:, 1], 1]).mean(-1)
    return np.concatenate([proportions(p), up / np.linalg.norm(p[..., WIDTH[0], :] - p[..., WIDTH[1], :],
                                                               axis=-1)[..., None]], -1)


def expression(scores: dict) -> np.ndarray:
    """(len(EXPRESSIONS) + 1,) MediaPipe's scores of the EXPRESSIONS, 0..1, then 1."""
    def mean(*names):
        return sum(float(scores.get(n, 0.0)) for n in names) / len(names)
    return np.array([mean('mouthSmileLeft', 'mouthSmileRight'), mean('eyeSquintLeft', 'eyeSquintRight'),
                     mean('browInnerUp', 'browOuterUpLeft', 'browInnerUp', 'browOuterUpRight'),
                     mean('browDownLeft', 'browDownRight'), mean('eyeBlinkLeft', 'eyeBlinkRight'), 1.0])


def model_id(model) -> str:
    """The head model's shape space and mean, hashed: the coefficients refine() moves mean nothing in another one."""
    return hashlib.sha256(np.asarray(model.comps, np.float32).tobytes()
                          + np.asarray(model.head_mean, np.float32).tobytes()).hexdigest()[:16]


@dataclass
class HeadShape:
    mean: np.ndarray            # (K,) the players' mean coefficients
    cov: np.ndarray             # (K, K) and their covariance
    face0: np.ndarray           # (468, 2) the average head's face points (only POINTS filled), feet
    face: np.ndarray            # (K, 468, 2) and their motion per coefficient
    photo_line: np.ndarray      # (E + 1, P) photo measure = expression(scores) @ photo_line (P = MEASURES)
    photo_sd: np.ndarray        # (P,) spread of what is left
    head_mean: np.ndarray       # (P,) the sculpts' measures: mean
    head_sd: np.ndarray         # (P,) and spread
    reliability: np.ndarray     # (P,) correlation of two pictures of one person
    turn_mean: np.ndarray       # () the sculpts' mouth_turn: mean
    turn_sd: np.ndarray         # () and spread
    model: str                  # model_id of the head model it belongs to

    def slopes(self) -> np.ndarray:
        """(P + 1, K) d _held / d coefficients at the average head."""
        at, step = self.surface(self.mean), 1e-3 * np.sqrt(np.diag(self.cov))[:, None, None]
        return ((_held(at + step * self.face) - _held(at - step * self.face)) / (2 * step[:, :, 0])).T

    def surface(self, coefs) -> np.ndarray:
        """(468, 2) feet: the face points of the head with these coefficients."""
        return self.face0 + np.tensordot(coefs, self.face, axes=1)

    def z(self, points, scores) -> np.ndarray:
        """(P,) how far out the picture's measures are, in photo spreads; points facing the front."""
        return np.clip((measures(points) - expression(scores) @ self.photo_line) / self.photo_sd, -MAX_Z, MAX_Z)


def refine(coefs, points, scores: dict, turn_deg: float, shape: HeadShape, *, strength: float = STRENGTH,
           noise: float = NOISE) -> np.ndarray:
    """(K,) the predicted coefficients made this person's (see the module notes). points: the picture's 468 face
    points turned to the front (headmodel.front_points); turn_deg: how far the face was turned."""
    start = shape.mean + strength * (np.asarray(coefs, float) - shape.mean)
    target = np.append(shape.head_mean + shape.head_sd * shape.z(points, scores), shape.turn_mean)
    rel = np.clip(shape.reliability, MIN_RELIABILITY, MAX_RELIABILITY)
    turned = np.clip((abs(turn_deg) - TURN_FREE_DEG) / (TURN_FULL_DEG - TURN_FREE_DEG), 0, 1)
    r = shape.head_sd ** 2 * (1 / rel - 1) * noise * (1 + (TURN_NOISE - 1) * turned)
    r = np.append(r, (MOUTH_HOLD * shape.turn_sd) ** 2)
    jac = shape.slopes()
    cj = shape.cov @ jac.T
    gain = np.linalg.solve(jac @ cj + np.diag(r), cj.T).T              # (K, P + 1)
    out = start
    for _ in range(ROUNDS):                                            # the measures are only nearly linear
        out = start + gain @ (target - _held(shape.surface(out)) + jac @ (out - start))
    return out


class SliderAim:
    """The measures (and the mouth's turn) of a target head, in the players' spreads, for densefit.fit_editor's sliders
    to meet. corr: correspond.load's table; head: gamehead.load_head's; target: (V, 3) of any unit."""

    def __init__(self, shape: HeadShape, corr, head, target):
        self._ids = list(POINTS)
        self._tri, self._bary = head.tris[corr.tri[self._ids]], corr.bary[self._ids]
        self._sd = np.append(shape.head_sd, shape.turn_sd)
        self._want = self._values(self._face(target))

    def _face(self, pos) -> np.ndarray:
        """(..., 468, 2) face points of a head (V, 3), or their motion for motions (V, 3, k) -> (k, 468, 2)."""
        pos = np.asarray(pos, float)
        if pos.ndim == 2:
            out = np.zeros((468, 2))
            out[self._ids] = np.einsum('nk,nkd->nd', self._bary, pos[self._tri])[:, :2]
            return out
        out = np.zeros((pos.shape[2], 468, 2))
        out[:, self._ids] = np.einsum('nk,nkdj->jnd', self._bary, pos[self._tri])[..., :2]
        return out

    def _values(self, face) -> np.ndarray:
        return _held(face) / self._sd

    def miss(self, pos) -> np.ndarray:
        """(K,) target minus head."""
        return self._want - self._values(self._face(pos))

    def slopes(self, pos, motions, step: float = 0.05) -> np.ndarray:
        """(K, k) change of the values per unit of each motion (V, 3, k) at the head pos."""
        at, d = self._face(pos), step * self._face(motions)
        return ((self._values(at + d) - self._values(at - d)) / (2 * step)).T


_FIELDS = ('mean', 'cov', 'face0', 'face', 'photo_line', 'photo_sd', 'head_mean', 'head_sd', 'reliability',
           'turn_mean', 'turn_sd')


def save(shape: HeadShape, path: Path = None):
    path = Path(HEADSHAPE if path is None else path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{k: getattr(shape, k) for k in _FIELDS}, model=np.array(shape.model),
                        measures=np.array(MEASURES))


def load(path: Path = None) -> HeadShape:
    """FileNotFoundError when missing, ValueError (one line) when made for other MEASURES."""
    path = Path(HEADSHAPE if path is None else path)
    if not path.is_file():
        raise FileNotFoundError(f'head shape table missing: {path} (make it with tools\\train_headshape.py)')
    with np.load(path) as z:
        if 'measures' not in z.files or tuple(str(p) for p in z['measures']) != tuple(MEASURES):
            raise ValueError(f'{path.name} was made for other measures: run tools\\train_headshape.py again')
        return HeadShape(**{k: z[k].astype(np.float64) for k in _FIELDS}, model=str(z['model']))
