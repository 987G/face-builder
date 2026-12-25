"""Face picture -> identity features: the numbers a face-recognition network reads off a face, which stay alike for one
person across pictures and differ between people. Two networks (MODELS):
- 'arcface': ArcFace ResNet-100 trained on Glint360K (insightface's antelopev2 pack, glintr100.onnx; models for
  non-commercial research only), 512 numbers. The backbone MICA, the best published single-photo head method, starts
  from. Run through onnxruntime.
- 'sface': SFace (OpenCV model zoo, Apache-2.0), 128 numbers. Run through OpenCV's FaceRecognizerSF.

Both take a 112 x 112 face aligned from five of the face tracker's points (the two iris centres, the nose tip, the two
mouth corners, left to right in the picture). ArcFace: the similarity transform (least squares, Umeyama) onto the
standard ArcFace five-point template (insightface's norm_crop), the crop as RGB scaled (x - 127.5) / 127.5 (the model
has no normalisation layers of its own; insightface's ArcFaceONNX does the same). SFace: OpenCV's alignCrop.
The network runs on the crop and, with flip (default), on its mirror image; the unit-length outputs are averaged and
scaled back to unit length.
features(rgb, points, embedder) joins several networks' features ('arcface+sface': 512 + 128 numbers).
One more feature model is not face recognition (SHAPE_MODELS): 'sheap', SHeaP's neutral head shape code (facescan.sheap;
300 FLAME shape numbers, not unit length; weights CC BY-NC 4.0, run through PyTorch). It joins like the others
('sheap+sface', 'sheap+arcface+sface').
The model files (data\\antelopev2\\glintr100.onnx, data\\sface\\face_recognition_sface_2021dec.onnx; gitignored) are
only ever loaded by onnxruntime / OpenCV as model data.
FACESCAN_THREADS (THREADS_ENV; the watcher sets 2 for its match process, which runs while the user plays) caps the
networks' worker threads: an onnxruntime session gets that many intra-op threads, one inter-op thread and no spinning
waits, and OpenCV's process-wide pool is set to it (cap_opencv, also applied by landmarks before the first face is
found). Unset, ArcFace gets ONNX_THREADS and OpenCV keeps its own pool size."""
import os
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / 'data'
MODEL = DATA / 'sface' / 'face_recognition_sface_2021dec.onnx'
ARCFACE_MODEL = DATA / 'antelopev2' / 'glintr100.onnx'
MODELS = ('arcface', 'sface')                 # face recognition networks
SHAPE_MODELS = ('sheap',)                      # single-photo head shape networks (facescan.sheap)
FEATURE_MODELS = MODELS + SHAPE_MODELS         # everything features() can join
DIMS = {'arcface': 512, 'sface': 128, 'sheap': 300}
DIM = DIMS['sface']
# MediaPipe points: iris centres (468, 473), nose tip (1), mouth corners (61, 291).
IRIS_CENTRES = (468, 473)
NOSE_TIP = 1
MOUTH_CORNERS = (61, 291)
# insightface's standard 112 x 112 ArcFace template (face_align.arcface_dst): eye, eye, nose tip, mouth, mouth.
ARCFACE_TEMPLATE = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                             [41.5493, 92.3655], [70.7299, 92.2041]])
ARCFACE_SIZE = 112
ONNX_THREADS = 6                 # onnxruntime threads for ArcFace (batch jobs stay at about 6 threads in all)
THREADS_ENV = 'FACESCAN_THREADS'

_recognizer = {}
_sessions = {}
_opencv_cap = None              # the OpenCV pool size cap_opencv set last


def thread_cap(environ=None) -> int | None:
    """FACESCAN_THREADS as a whole number above 0; None when unset or anything else (no cap)."""
    raw = ((os.environ if environ is None else environ).get(THREADS_ENV) or '').strip()
    try:
        n = int(raw)
    except ValueError:
        return None
    return n if n > 0 else None


def cap_opencv():
    """With FACESCAN_THREADS set, OpenCV's own worker pool (process-wide) gets that many threads."""
    global _opencv_cap
    n = thread_cap()
    if n is not None and n != _opencv_cap:
        import cv2
        cv2.setNumThreads(n)
        _opencv_cap = n


def model_path(model: str = 'sface') -> Path:
    if model not in FEATURE_MODELS:
        raise ValueError(f'identity model must be one of {FEATURE_MODELS}, got {model!r}')
    if model == 'sheap':
        from . import sheap
        return sheap.MODEL
    return MODEL if model == 'sface' else ARCFACE_MODEL


def check_model(path: Path = None, model: str = 'sface') -> Path:
    """The model file's path; FileNotFoundError with one plain line when it is missing (or, for ArcFace, when
    onnxruntime is not installed; for SHeaP, PyTorch)."""
    path = Path(model_path(model) if path is None else path)
    if model == 'sheap':
        from . import sheap
        return sheap.check_model(path)
    if not path.is_file():
        source = ('face_recognition_sface_2021dec.onnx from the OpenCV model zoo' if model == 'sface' else
                  'glintr100.onnx from insightface\'s antelopev2.zip')
        raise FileNotFoundError(f'face recognition model missing: {path} ({source})')
    if model == 'arcface':
        try:
            import onnxruntime  # noqa: F401
        except ImportError:
            raise FileNotFoundError('onnxruntime is not installed (the ArcFace face recognition model needs it)') \
                from None
    return path


def check_embedder(embedder: str):
    """Every model an embedder ('arcface', 'sface', 'arcface+sface', 'sheap+sface', ...) reads is present
    (check_model)."""
    for m in embedder_models(embedder):
        check_model(model=m)


def embedder_models(embedder: str) -> tuple:
    parts = tuple(embedder.split('+'))
    for m in parts:
        model_path(m)
    return parts


def _get_recognizer(path: Path = None):
    path = check_model(path)
    key = str(path.resolve())
    cap_opencv()
    if key not in _recognizer:
        import cv2
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)    # quiet OpenCV's backend notes
        # as bytes: OpenCV cannot open a path with letters outside the PC's code page (an accent in a user's name)
        _recognizer[key] = cv2.FaceRecognizerSF.create('onnx', np.frombuffer(path.read_bytes(), np.uint8),
                                                       np.zeros(0, np.uint8))
    return _recognizer[key]


def _get_session(path: Path = None):
    """The ArcFace onnxruntime session (one per model file and thread cap)."""
    path = check_model(path, 'arcface')
    cap = thread_cap()
    key = (str(path.resolve()), cap)
    if key not in _sessions:
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        opts.intra_op_num_threads = cap or ONNX_THREADS
        opts.inter_op_num_threads = 1
        if cap:                         # idle workers sleep instead of spinning on a core the game wants
            opts.add_session_config_entry('session.intra_op.allow_spinning', '0')
        _sessions[key] = ort.InferenceSession(str(path), opts, providers=['CPUExecutionProvider'])
    return _sessions[key]


def five_points(points) -> np.ndarray:
    """(5, 2) pixels in SFace's order, left to right in the picture: eye, eye, nose tip, mouth corner, mouth corner."""
    p = np.asarray(points, float)
    if p.ndim != 2 or p.shape[0] < 478 or p.shape[1] < 2:
        raise ValueError(f'expected (478, 3) face points, got {p.shape}')
    eyes = sorted((p[i, :2] for i in IRIS_CENTRES), key=lambda q: q[0])
    mouth = sorted((p[i, :2] for i in MOUTH_CORNERS), key=lambda q: q[0])
    return np.array([*eyes, p[NOSE_TIP, :2], *mouth])


def similarity_to(src, dst) -> np.ndarray:
    """(2, 3) the least-squares similarity (rotation, uniform scale, shift; Umeyama) taking points src onto dst."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    u, s, vt = np.linalg.svd(b.T @ a / len(src))
    d = np.array([1.0, np.sign(np.linalg.det(u @ vt))])
    r = u @ np.diag(d) @ vt
    scale = (s * d).sum() / ((a ** 2).sum() / len(src))
    return np.hstack([scale * r, (md - scale * r @ ms)[:, None]])


def arcface_crop(rgb, points) -> np.ndarray:
    """(112, 112, 3) uint8 RGB: the face warped onto the ArcFace template (as insightface's norm_crop)."""
    import cv2
    cap_opencv()
    m = similarity_to(five_points(points), ARCFACE_TEMPLATE)
    return cv2.warpAffine(np.ascontiguousarray(np.asarray(rgb, np.uint8)), m, (ARCFACE_SIZE, ARCFACE_SIZE),
                          borderValue=0.0)


def aligned_face(rgb, points, path: Path = None) -> np.ndarray:
    """(112, 112, 3) uint8 BGR: the face cut out and aligned as SFace expects."""
    rec = _get_recognizer(path)
    five = five_points(points)
    p = np.asarray(points, float)
    x0, y0 = p[:, :2].min(0)
    x1, y1 = p[:, :2].max(0)
    row = np.concatenate([[x0, y0, x1 - x0, y1 - y0], five.ravel(), [1.0]]).astype(np.float32)[None]
    bgr = np.ascontiguousarray(np.asarray(rgb, np.uint8)[:, :, ::-1])
    return rec.alignCrop(bgr, row)


def _unit(f, dim) -> np.ndarray:
    f = np.asarray(f, np.float64).ravel()
    if f.shape != (dim,) or not np.isfinite(f).all():
        raise ValueError(f'face recognition returned {f.shape} features')
    return f / np.linalg.norm(f)


def embed(rgb, points, model: str = 'sface', *, path: Path = None, flip: bool = True) -> np.ndarray:
    """(DIMS[model],) unit-length identity features of the face at `points` (MediaPipe pixels, (478, 3)) in `rgb`
    ((H, W, 3) uint8 RGB). model: 'arcface' or 'sface'; flip: average with the mirror image's features.
    model 'sheap': SHeaP's head shape code instead (sheap.shape_code: 300 numbers, not unit length, no mirror image,
    since a mirrored head has other shape numbers).
    FileNotFoundError (one line) when the model file, or for ArcFace onnxruntime, is missing."""
    path = check_model(path, model)
    if model == 'sheap':
        from .sheap import shape_code
        return shape_code(rgb, points, path=path)
    dim = DIMS[model]
    if model == 'sface':
        rec = _get_recognizer(path)
        crop = aligned_face(rgb, points, path)
        crops = [crop, np.ascontiguousarray(crop[:, ::-1])] if flip else [crop]
        out = sum(_unit(rec.feature(c), dim) for c in crops)
    else:
        sess = _get_session(path)
        crop = arcface_crop(rgb, points)
        crops = [crop, crop[:, ::-1]] if flip else [crop]
        blob = ((np.stack(crops).astype(np.float32) - 127.5) / 127.5).transpose(0, 3, 1, 2)
        name = sess.get_inputs()[0].name
        outs = [sess.run(None, {name: np.ascontiguousarray(b[None])})[0] for b in blob]   # the model takes batch 1
        out = sum(_unit(o, dim) for o in outs)
    return out / np.linalg.norm(out)


def features(rgb, points, embedder: str = 'sface') -> np.ndarray:
    """The identity features an embedder reads: one model's embed(), or several joined ('arcface+sface',
    'sheap+arcface+sface')."""
    return np.concatenate([embed(rgb, points, m) for m in embedder_models(embedder)])
