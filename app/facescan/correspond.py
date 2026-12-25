"""MediaPipe's canonical face and the table that ties its 468 points to the Switch head's surface.

The canonical face is read from the model file itself: face_landmarker.task is a zip whose
geometry_pipeline_metadata_landmarks.binarypb is a protobuf GeometryPipelineMetadata:
  field 1 canonical_mesh (Mesh3d): 1 vertex_type (0 = VERTEX_PT), 2 primitive_type (0 = TRIANGLE),
    3 vertex_buffer (float, 5 per vertex: x, y, z, u, v; centimetres, y up, face looking toward +z),
    4 index_buffer (uint32, 3 per triangle)
  field 2 procrustes_landmark_basis, field 3 input_source (not used here).
Read with a minimal hand-written protobuf reader (packed and unpacked repeated fields both accepted).

The table (data/mp_to_head.npz, made once by tools/make_correspondence.py) holds no game data: for each canonical
point i, tri[i] (a row of GameHead.tris) and bary[i] (weights of that triangle's corners), the canonical face after
its similarity alignment to the head (feet), and the anchor pairs used for the alignment (see Corr for which face
each part comes from).

Face-outline points (MediaPipe's oval, e.g. 234 / 454, and the chin 152) lie on the face's silhouette, so their head
triangles barely face forward (normal . +z down to 0.002). The bending step should weight them low (their depth and
their match to the head are the least certain); the painting step fades them by the same facing."""
import struct
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / 'data'
MODEL = DATA / 'face_landmarker.task'
TABLE = DATA / 'mp_to_head.npz'
METADATA = 'geometry_pipeline_metadata_landmarks.binarypb'
N_CANON = 468

# name -> MediaPipe canonical point id
ANCHOR_MP = {
    'nose_tip': 1,
    'right_eye_outer': 33, 'left_eye_outer': 263,     # subject's right / left
    'right_eye_inner': 133, 'left_eye_inner': 362,
    'mouth_right': 61, 'mouth_left': 291,
    'chin': 152, 'forehead': 10,
}


@dataclass
class Corr:
    """The face-to-head table. It holds two faces on purpose:

    - mp_canonical is MediaPipe's canonical face after the SIMILARITY alignment only (scale, rotation, shift; not
      warped). Its proportions are MediaPipe's average face. The bending step Procrustes-fits a photo's points to
      mp_canonical and applies the difference (photo - mp_canonical) at tri/bary on the head.
    - tri/bary come from the WARPED face: the aligned face plus a smooth warp that puts each anchor exactly on its head
      vertex, then snapped to the closest forward-facing head01 triangle. So tri/bary say WHERE on the head each point
      acts, while mp_canonical is the BASE the photo is measured against.
    Consequence: surface(tri, bary) - mp_canonical is not zero (median 3.5 mm, up to 10.8 mm) and must never be used
    as an offset that should be zero (it is the game head's own shape minus the average face).
    """
    tri: np.ndarray            # (468,) int, row of GameHead.tris
    bary: np.ndarray           # (468, 3) float, weights of that triangle's three corners
    mp_canonical: np.ndarray   # (468, 3) float, canonical face in feet after similarity alignment to the head
    anchors: dict              # name -> (MediaPipe id, head vertex id)


# --- minimal protobuf reader ---------------------------------------------------------------------------------------

def _varint(b, i):
    r = s = 0
    while True:
        if i >= len(b):
            raise ValueError('truncated protobuf varint')
        c = b[i]
        i += 1
        r |= (c & 0x7F) << s
        s += 7
        if c < 0x80:
            return r, i


def pb_fields(b):
    """Yield (field number, wire type, value) of one protobuf message; value is int (varint), bytes (fixed or
    length-delimited)."""
    i, n = 0, len(b)
    while i < n:
        key, i = _varint(b, i)
        f, w = key >> 3, key & 7
        if w == 0:
            v, i = _varint(b, i)
        elif w in (1, 2, 5):
            if w == 2:
                ln, i = _varint(b, i)
            else:
                ln = 8 if w == 1 else 4
            if i + ln > n:
                raise ValueError(f'protobuf field {f} runs past the end ({i + ln} > {n})')
            v, i = b[i:i + ln], i + ln
        else:
            raise ValueError(f'unsupported protobuf wire type {w} at {i}')
        yield f, w, v


def _repeated_float(fields, num):
    out = []
    for f, w, v in fields:
        if f != num:
            continue
        if w == 5:
            out.append(struct.unpack('<f', v)[0])
        elif w == 2:                         # packed
            out.extend(struct.unpack(f'<{len(v) // 4}f', v))
    return np.array(out, np.float64)


def _repeated_uint(fields, num):
    out = []
    for f, w, v in fields:
        if f != num:
            continue
        if w == 0:
            out.append(v)
        elif w == 2:                         # packed
            i = 0
            while i < len(v):
                x, i = _varint(v, i)
                out.append(x)
    return np.array(out, np.int64)


def read_canonical(model: Path = MODEL):
    """MediaPipe's canonical face from the model file: (verts (468, 3) cm, uv (468, 2), tris (T, 3))."""
    with zipfile.ZipFile(model) as z:
        meta = z.read(METADATA)
    mesh = next((v for f, w, v in pb_fields(meta) if f == 1 and w == 2), None)
    if mesh is None:
        raise ValueError('no canonical mesh in the geometry metadata')
    fields = list(pb_fields(mesh))
    vtype = next((v for f, w, v in fields if f == 1 and w == 0), 0)
    if vtype != 0:
        raise ValueError(f'unexpected vertex type {vtype} (expected VERTEX_PT)')
    vb = _repeated_float(fields, 3)
    ib = _repeated_uint(fields, 4)
    if len(vb) != N_CANON * 5 or len(ib) % 3:
        raise ValueError(f'canonical mesh: {len(vb)} floats, {len(ib)} indices')
    vb = vb.reshape(N_CANON, 5)
    return vb[:, :3].copy(), vb[:, 3:].copy(), ib.reshape(-1, 3)


# --- alignment helper ------------------------------------------------------------------------------------------------

def similarity(src, dst, weights=None):
    """Least-squares similarity (Umeyama, no reflection): s, R, t with dst ~ s * src @ R.T + t."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    w = np.ones(len(src)) if weights is None else np.asarray(weights, float)
    w = w / w.sum()
    ms, md = w @ src, w @ dst
    a, b = src - ms, dst - md
    cov = (b * w[:, None]).T @ a
    u, sv, vt = np.linalg.svd(cov)
    d = np.ones(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        d[-1] = -1
    r = u @ np.diag(d) @ vt
    var = (w * (a ** 2).sum(1)).sum()
    s = (sv * d).sum() / var
    return s, r, md - s * r @ ms


# --- table -------------------------------------------------------------------------------------------------------

def load(path: Path = TABLE) -> Corr:
    with np.load(path, allow_pickle=False) as z:
        names = [str(n) for n in z['anchor_names']]
        anchors = {n: (int(m), int(v)) for n, m, v in zip(names, z['anchor_mp'], z['anchor_head'])}
        return Corr(tri=z['tri'].astype(np.int64), bary=z['bary'].astype(np.float64),
                    mp_canonical=z['mp_canonical'].astype(np.float64), anchors=anchors)


def save(path: Path, corr: Corr):
    names = list(corr.anchors)
    np.savez_compressed(
        path, tri=corr.tri.astype(np.int32), bary=corr.bary.astype(np.float64),
        mp_canonical=corr.mp_canonical.astype(np.float64), anchor_names=np.array(names),
        anchor_mp=np.array([corr.anchors[n][0] for n in names], np.int32),
        anchor_head=np.array([corr.anchors[n][1] for n in names], np.int32))
