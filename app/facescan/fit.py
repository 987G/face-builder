"""Pose and camera helpers shared by the matcher (v1's head bend, fit(), was retired in Task T4).

- pose(canon, q, w): the weighted similarity putting face points q (MediaPipe pixels turned into a right-handed frame:
  (x, -y, -z), x right, y up, z toward the camera) on a reference face: q ~ s R c + t (Umeyama start, then least
  squares with depth residuals counted POSE_Z as much as x / y, MediaPipe's depth being weak).
- surface_points / point_weights: the head surface points matched to MediaPipe's 468 face points (Corr.tri / bary)
  and their weights (how directly their head triangle faces forward, in [W_MIN, 1]).
- Camera: weak perspective (scaled orthographic) from a pose fit (project_pose), plus an optional smooth 2-D correction
  near the face (project; styles.head_camera makes it with _rbf and near_face so the head's matched surface points
  land on the photo's points); facing() = the normal turned into the camera frame, its component toward the camera.
- vertex_normals: area-weighted normals from the triangles, summed over all vertices sharing a position.
BROW_UPPER and FOREHEAD_WEIGHT: the upper eyebrow points and the weight multiplier of points above them (a cap or hair
often hides them; shapefit and the lookalike gallery use it).
"""
from dataclasses import dataclass

import numpy as np

from .correspond import similarity

FT = 304.8                    # millimetres per foot
DEPTH = 0.4                   # weight of MediaPipe's depth against x / y in the pose fit
W_MIN = 0.05                  # weight of a point whose head triangle faces sideways
W_FACING = 0.5                # facing (triangle normal . +z) at and above which a point has full weight
SMOOTH = 10.0                 # RBF smoothing (mm of kernel) at full weight; / w for weaker points
NEAR_MM, FAR_MM = 15.0, 60.0
WARP_SMOOTH = 0.05            # RBF smoothing of the camera correction (mm of kernel)
POSE_Z = DEPTH                # weight of depth residuals in the pose fit (x / y count 1)
BROW_UPPER = (70, 63, 105, 66, 107, 300, 293, 334, 296, 336)   # MediaPipe's upper eyebrow points
FOREHEAD_WEIGHT = 0.2         # weight multiplier of points above the eyebrows (a cap or hair often hides them)
CHUNK = 4096                  # rows per block when evaluating fields at many points (memory ~ CHUNK x 468 x 24 B)


@dataclass
class Camera:
    """Photo pixels of head-frame points: weak perspective (s, R, t) plus a smooth correction near the face."""
    s: float                      # pixels per foot
    r: np.ndarray                 # (3, 3) head frame -> camera frame
    t: np.ndarray                 # (3,) camera frame shift, pixels (x right, y up, z toward the camera)
    image_wh: tuple
    warp: object = None           # f(p_mm (M, 3)) -> (M, 2) pixel correction, already faded away from the face

    def project_pose(self, p_ft):
        """Pixels by the fitted pose alone (weak perspective)."""
        p_ft = np.atleast_2d(np.asarray(p_ft, float))
        q = self.s * p_ft @ self.r.T + self.t
        return np.stack([q[:, 0], -q[:, 1]], 1)

    def project(self, p_ft):
        """Pixels of points on the head: the pose plus the correction near the face (when set)."""
        uv = self.project_pose(p_ft)
        if self.warp is not None:
            uv = uv + self.warp(np.atleast_2d(np.asarray(p_ft, float)) * FT)
        return uv

    def facing(self, nrm):
        """Cosine between each normal and the direction toward the camera."""
        n = np.atleast_2d(np.asarray(nrm, float)) @ self.r.T
        return n[:, 2] / np.maximum(np.linalg.norm(n, axis=1), 1e-12)


def _smoothstep(a, b, x):
    u = np.clip((x - a) / (b - a), 0.0, 1.0)
    return u * u * (3 - 2 * u)


def surface_points(pos, head, corr):
    t = head.tris[corr.tri]
    return np.einsum('nk,nkd->nd', corr.bary, pos[t])


def point_weights(head, corr):
    a, b, c = (head.pos[head.tris[corr.tri]][:, k] for k in range(3))
    n = np.cross(b - a, c - a)
    nz = n[:, 2] / np.maximum(np.linalg.norm(n, axis=1), 1e-30)
    return np.clip(nz / W_FACING, W_MIN, 1.0)


def _rbf(centres_mm, values, weights, smooth=None):
    """Smoothing polyharmonic (|r|) RBF with an affine part. Returns f(x_mm) -> (M, D)."""
    smooth = SMOOTH if smooth is None else smooth
    k = len(centres_mm)
    phi = -np.linalg.norm(centres_mm[:, None] - centres_mm[None], axis=-1)   # -|r|: conditionally positive definite
    phi[np.diag_indices(k)] += smooth / weights
    p = np.hstack([np.ones((k, 1)), centres_mm])
    a = np.zeros((k + 4, k + 4))
    a[:k, :k], a[:k, k:], a[k:, :k] = phi, p, p.T
    rhs = np.vstack([values, np.zeros((4, values.shape[1]))])
    sol = np.linalg.solve(a, rhs)
    w, poly = sol[:k], sol[k:]

    def f(x):
        out = np.empty((len(x), values.shape[1]))
        for i in range(0, len(x), CHUNK):
            b = x[i:i + CHUNK]
            out[i:i + CHUNK] = -_dist(b, centres_mm) @ w + np.hstack([np.ones((len(b), 1)), b]) @ poly
        return out
    return f


def _dist(a, b):
    """(len(a), len(b)) distances without (len(a), len(b), 3) temporaries."""
    d2 = (a * a).sum(1)[:, None] + (b * b).sum(1)[None] - 2 * a @ b.T
    return np.sqrt(np.maximum(d2, 0.0))


def near_face(pos_mm, anchors_mm):
    d = np.empty(len(pos_mm))
    for i in range(0, len(pos_mm), CHUNK):
        d[i:i + CHUNK] = _dist(pos_mm[i:i + CHUNK], anchors_mm).min(1)
    return _smoothstep(FAR_MM, NEAR_MM, d)


def vertex_normals(pos, head):
    n = head.n_head01
    out = head.nrm / np.maximum(np.linalg.norm(head.nrm, axis=1, keepdims=True), 1e-12)
    out = out.copy()
    t = head.tris
    fn = np.cross(pos[t[:, 1]] - pos[t[:, 0]], pos[t[:, 2]] - pos[t[:, 0]])
    _, grp = np.unique(np.round(head.pos[:n], 6), axis=0, return_inverse=True)
    grp = grp.ravel()
    acc = np.zeros((grp.max() + 1, 3))
    for k in range(3):
        np.add.at(acc, grp[t[:, k]], fn)
    acc /= np.maximum(np.linalg.norm(acc, axis=1, keepdims=True), 1e-30)
    out[:n] = acc[grp]
    return out


def pose(canon, q, w, z_weight=None):
    """Weighted similarity q ~ s R c + t with depth residuals counted z_weight as much as x / y: Umeyama start, then
    least squares over rotation vector, log scale and shift."""
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation
    z_weight = POSE_Z if z_weight is None else z_weight
    s, r, t = similarity(canon, q, w)
    if z_weight == 1:
        return s, r, t
    axis = np.array([1.0, 1.0, z_weight])
    sw = np.sqrt(w / w.sum())[:, None]
    c0 = canon.mean(0)

    def unpack(x):
        rr = Rotation.from_rotvec(x[:3]).as_matrix()
        return np.exp(x[3]), rr, x[4:]

    def res(x):                                           # shift relative to the centred canonical face
        ss, rr, tt = unpack(x)
        return (((q - (ss * (canon - c0) @ rr.T + tt)) * axis) * sw).ravel()

    x0 = np.concatenate([Rotation.from_matrix(r).as_rotvec(), [np.log(s)], s * r @ c0 + t])
    sol = least_squares(res, x0, x_scale='jac', xtol=1e-12, ftol=1e-12, gtol=1e-12)
    ss, rr, tt = unpack(sol.x)
    return ss, rr, tt - ss * rr @ c0
