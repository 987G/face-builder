"""Age from a face picture, and the face regions where age shows (Face Scan v2, T7).

Age: insightface's genderage network (antelopev2 pack, genderage.onnx; the same approved download as the ArcFace
model in identity.py, non-commercial research only), run through onnxruntime at most MAX_THREADS threads.
It is fed as insightface's Attribute.get feeds it: a 96 x 96 crop centred on the face detector's box, its side 1.5 x
the box's longer side (MARGIN), as RGB 0..255 (the model subtracts and scales by itself: its first nodes
are _minusscalar0 / _mulscalar0, so insightface's input mean is 0 and std 1). Output fc1 = (female, male, age / 100).
insightface's box comes from its SCRFD detector; here the face tracker's points stand in (landmarks.py, as everywhere
in the package): the box of the 468 mesh points times BOX_SCALE, turned upright (UPRIGHT), without the mirror image
(FLIP): the variant with the best rank agreement on half the MLB headshots whose age the game's roster knows
(tools\\train_aging.py `sanity`, evidence\\v2-aging\\AGES.md); the other variants were within noise of it.
The estimate runs about 20 years above the roster age on MLB headshots and 13 above on retired players' photos, and
ranks ages well only over a wide range (CelebA-HQ young / not young AUC 0.87; within the roster's 23-36 range
Spearman 0.2): a ranking feature, not years.

Regions (region_box / region_crops), in face units: the face frame of the tracker points (face_frame: origin midway
between the cheek outline points 234 and 454, x along the eye line 33 -> 263, y down, unit = the face width W along
the eye line), each box anchored on the face's own points so a turned or long face keeps its parts in the box:
- 'forehead': brow end to brow end, from the brow tops up past the mesh top (forehead lines);
- 'eyes': both eyes with the lids and the under-eye down to the cheek top (eye bags);
- 'corners': two boxes centred on the outer eye corners (picture-left first): the whole eye and the skin out to the
  temple (crow's feet);
- 'folds': nose wings to well below the mouth corners, past them on both sides (smile lines, mouth included);
- 'face': the whole face with some hair (overall age).
Crops are upright (turned so the eye line is level), bicubic, grey outside the picture."""
import os
from pathlib import Path

import numpy as np

from .identity import thread_cap

DATA = Path(__file__).resolve().parent / 'data'
PACK = DATA / 'antelopev2' / 'antelopev2.zip'
MEMBER = 'antelopev2/genderage.onnx'
MODEL = DATA / 'antelopev2' / 'genderage.onnx'
INPUT_SIZE = 96
MARGIN = 1.5                   # insightface Attribute.get: crop side = 1.5 x the box's longer side
BOX_SCALE = 1.1                # the tracker's mesh box x BOX_SCALE stands in for SCRFD's box
UPRIGHT = True                 # turn the crop so the eye line is level (insightface does not)
FLIP = False                   # average the age of the crop and of its mirror image
MAX_THREADS = 2
MESH = 468                     # face-mesh points (the 10 iris points after them are not part of the box)
REGIONS = ('forehead', 'eyes', 'corners', 'folds', 'face')
GREY = 128

_sessions = {}


def extract_model(pack: Path = PACK, out: Path = MODEL) -> Path:
    """Copy only genderage.onnx out of the antelopev2 pack (nothing else is unpacked); an existing file is kept."""
    out, pack = Path(out), Path(pack)
    if out.is_file():
        return out
    if not pack.is_file():
        raise FileNotFoundError(f'antelopev2.zip missing: {pack} (the age model is copied out of it)')
    import zipfile
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + '.tmp')
    with zipfile.ZipFile(pack) as z:
        if MEMBER not in z.namelist():
            raise FileNotFoundError(f'{pack} holds no {MEMBER}')
        with z.open(MEMBER) as src, open(tmp, 'wb') as dst:
            while chunk := src.read(1 << 20):
                dst.write(chunk)
    os.replace(tmp, out)
    return out


def check_model(path: Path = None) -> Path:
    """The model file's path; FileNotFoundError with one plain line when it or onnxruntime is missing."""
    path = Path(MODEL if path is None else path)
    if not path.is_file():
        raise FileNotFoundError(f"age model missing: {path} (genderage.onnx from insightface's antelopev2.zip; "
                                'tools\\train_aging.py extract)')
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        raise FileNotFoundError('onnxruntime is not installed (the age model needs it)') from None
    return path


def _get_session(path: Path):
    """The onnxruntime session: at most MAX_THREADS intra-op threads (fewer with FACESCAN_THREADS), one inter-op
    thread, no spinning waits."""
    threads = min(thread_cap() or MAX_THREADS, MAX_THREADS)
    key = (str(Path(path).resolve()), threads)
    if key not in _sessions:
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.add_session_config_entry('session.intra_op.allow_spinning', '0')
        _sessions[key] = ort.InferenceSession(str(path), opts, providers=['CPUExecutionProvider'])
    return _sessions[key]


def face_box(points, scale: float = BOX_SCALE) -> tuple:
    """(cx, cy, side): centre and longer side of the box standing in for insightface's detector box (the 468 mesh
    points' box, its longer side times scale), in picture pixels."""
    p = np.asarray(points, float)[:MESH, :2]
    (x0, y0), (x1, y1) = p.min(0), p.max(0)
    return (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) * scale


def age_crop(rgb, points, scale: float = BOX_SCALE, upright: bool = UPRIGHT) -> np.ndarray:
    """(96, 96, 3) uint8 RGB as insightface's Attribute.get cuts it (face_align.transform): centred on the box,
    96 / (1.5 x side) pixels per picture pixel, black outside the picture. upright: turned so the eye line is level
    (insightface does not turn)."""
    import cv2
    cx, cy, side = face_box(points, scale)
    s = INPUT_SIZE / (side * MARGIN)
    a = 0.0
    if upright:
        p = np.asarray(points, float)
        d = p[263, :2] - p[33, :2]
        a = -np.arctan2(d[1], d[0])
    r = s * np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    m = np.hstack([r, (np.array([INPUT_SIZE / 2, INPUT_SIZE / 2]) - r @ [cx, cy])[:, None]])
    return cv2.warpAffine(np.ascontiguousarray(np.asarray(rgb, np.uint8)), m, (INPUT_SIZE, INPUT_SIZE),
                          borderValue=0.0)


def run_model(crops, path: Path = None) -> np.ndarray:
    """Ages in years of 96 x 96 RGB crops (age_crop), one network run each (the model takes batch 1)."""
    path = check_model(path)
    sess = _get_session(path)
    name = sess.get_inputs()[0].name
    ages = []
    for c in crops:
        blob = np.ascontiguousarray(np.asarray(c, np.float32).transpose(2, 0, 1)[None])
        out = np.asarray(sess.run(None, {name: blob})[0], np.float64).ravel()
        if out.shape != (3,) or not np.isfinite(out).all():
            raise ValueError(f'age model returned {out.shape} numbers')
        ages.append(out[2] * 100)
    return np.array(ages)


def estimate_age(rgb, points, *, path: Path = None, flip: bool = FLIP, scale: float = BOX_SCALE,
                 upright: bool = UPRIGHT) -> float:
    """Age in years of the face at `points` (tracker pixels, (478, 3)) in `rgb` ((H, W, 3) uint8 RGB); with flip,
    the mean of the crop's and its mirror image's ages. FileNotFoundError (one line) when the model is missing."""
    crop = age_crop(rgb, points, scale, upright)
    return float(run_model([crop, crop[:, ::-1]] if flip else [crop], path).mean())


def face_frame(points) -> tuple:
    """(origin, u, v, W): origin midway between cheek outline points 234 / 454, u the unit vector along the eye line
    (outer eye corners 33 -> 263, picture left to right), v = u turned 90 deg (down the face), W the face width
    (234 -> 454 along u)."""
    p = np.asarray(points, float)[:, :2]
    u = p[263] - p[33]
    u = u / np.linalg.norm(u)
    v = np.array([-u[1], u[0]])
    o = (p[234] + p[454]) / 2
    return o, u, v, float(abs(np.dot(p[454] - p[234], u)))


def face_units(points) -> np.ndarray:
    """(N, 2) every point in face units (face_frame)."""
    o, u, v, w = face_frame(points)
    d = np.asarray(points, float)[:, :2] - o
    return np.stack([d @ u, d @ v], 1) / w


def _span(top, bottom, cx, hw):
    return (float(cx), float((top + bottom) / 2), float(hw), float((bottom - top) / 2))


def region_box(points, region: str) -> list:
    """[(cx, cy, half_w, half_h)] in face units: one box, or two for 'corners' (picture-left eye first)."""
    if region not in REGIONS:
        raise ValueError(f'region must be one of {REGIONS}, got {region!r}')
    q = face_units(points)
    mx = lambda a, b: (q[a, 0] + q[b, 0]) / 2
    my = lambda a, b: (q[a, 1] + q[b, 1]) / 2
    if region == 'forehead':
        return [_span(q[10, 1] - 0.08, my(105, 334) + 0.03, mx(107, 336), (q[300, 0] - q[70, 0]) / 2 + 0.02)]
    if region == 'eyes':
        return [_span(my(159, 386) - 0.07, my(145, 374) + 0.14, mx(133, 362), (q[263, 0] - q[33, 0]) / 2 + 0.10)]
    if region == 'corners':
        return [(float(q[i, 0]), float(q[i, 1]), 0.2, 0.2) for i in (33, 263)]
    if region == 'folds':
        return [_span(my(129, 358) - 0.03, my(61, 291) + 0.13, mx(61, 291), (q[291, 0] - q[61, 0]) / 2 + 0.2)]
    top, bottom = q[10, 1] - 0.15, q[152, 1] + 0.08
    return [_span(top, bottom, mx(133, 362), (bottom - top) / 2)]


def fit_box(box, size) -> tuple:
    """The box widened (never narrowed) about its centre to the aspect of size (w, h)."""
    cx, cy, hw, hh = box
    a = size[0] / size[1]
    if hw / hh < a:
        hw = hh * a
    else:
        hh = hw / a
    return cx, cy, hw, hh


def region_crops(rgb, points, region: str, size) -> list:
    """[(h, w, 3) uint8 RGB] upright crops of the region's box(es) (region_box, widened to size = (w, h))."""
    import cv2
    o, u, v, w = face_frame(points)
    out = []
    for box in region_box(points, region):
        cx, cy, hw, hh = fit_box(box, size)
        sx, sy = 2 * hw / size[0] * w, 2 * hh / size[1] * w            # picture px per crop px along u, v
        t = o + w * ((cx - hw) * u + (cy - hh) * v) + 0.5 * sx * u + 0.5 * sy * v
        m = np.array([[sx * u[0], sy * v[0], t[0]], [sx * u[1], sy * v[1], t[1]]])
        out.append(cv2.warpAffine(np.ascontiguousarray(np.asarray(rgb, np.uint8)), m, tuple(int(s) for s in size),
                                  flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT,
                                  borderValue=(GREY, GREY, GREY)))
    return out
