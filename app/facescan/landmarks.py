"""Face points from any picture: Google MediaPipe's face landmarker (tasks API, IMAGE mode).

478 points per face: 468 face-mesh points (MediaPipe's canonical numbering) plus 10 iris points. x, y are pixels in
the picture as loaded by load_picture (upright, longest side at most MAX_SIDE); z is MediaPipe's relative depth,
scaled by the picture width like x (smaller = nearer the camera).

Threads: MediaPipe's Python API has no thread setting (BaseOptions takes the model and a CPU / GPU delegate,
FaceLandmarkerOptions no threads), so its own pool cannot be capped from here. With FACESCAN_THREADS set, creating the
landmarker applies OpenCV's process-wide cap (identity.cap_opencv): face points come first in every match, before the
other OpenCV users."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .errors import BadPicture

MODEL = Path(__file__).resolve().parent / 'data' / 'face_landmarker.task'
MAX_SIDE = 2048
N_POINTS = 478


class NoFace(BadPicture):
    """No face found in the picture."""


def load_picture(path: Path) -> np.ndarray:
    """(H, W, 3) uint8 RGB: EXIF orientation applied, longest side scaled down to at most MAX_SIDE."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        im = im.convert('RGB')
        w, h = im.size
        s = MAX_SIDE / max(w, h)
        if s < 1:
            im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
        return np.asarray(im, dtype=np.uint8).copy()


_landmarker = None


def _get_landmarker():
    global _landmarker
    if _landmarker is None:
        if not MODEL.is_file():
            raise FileNotFoundError(f'MediaPipe model missing: {MODEL}')
        from .identity import cap_opencv
        cap_opencv()
        from mediapipe.tasks.python import BaseOptions, vision
        opts = vision.FaceLandmarkerOptions(
            # as bytes: with a path MediaPipe ends the whole process when a folder has an accent in its name
            base_options=BaseOptions(model_asset_buffer=MODEL.read_bytes()),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=4,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            output_face_blendshapes=True)
        _landmarker = vision.FaceLandmarker.create_from_options(opts)
    return _landmarker


def _points(landmarks, w, h) -> np.ndarray:
    """(478, 3) pixels from one face's normalized landmarks. A face without the 10 iris points (468 points: a model
    without iris refinement) is a setup error, not a missing face."""
    p = np.array([[q.x * w, q.y * h, q.z * w] for q in landmarks], np.float64)
    if len(p) != N_POINTS:
        raise ValueError(f'face landmarker returned {len(p)} points per face, expected {N_POINTS} '
                         f'(468 face points + 10 iris points); check {MODEL.name}')
    return p


def detect(rgb: np.ndarray) -> np.ndarray:
    """(478, 3) float64 points of the largest face in the picture (largest = biggest point bounding box).
    Raises NoFace when there is none."""
    return detect_with_scores(rgb)[0]


def detect_with_scores(rgb: np.ndarray) -> tuple:
    """detect() plus the largest face's 52 expression scores (MediaPipe blendshapes: category name -> 0..1, e.g.
    'jawOpen', 'mouthSmileLeft'; '_neutral' is one of the 52)."""
    return detect_all_with_scores(rgb)[0]


def detect_all_with_scores(rgb: np.ndarray) -> list:
    """[(points, scores)] of every face the landmarker finds (at most 4), largest first (biggest point bounding box,
    the first of equal ones kept first). Raises NoFace when there is none."""
    import mediapipe as mp
    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f'expected (H, W, 3) RGB, got {rgb.shape}')
    h, w = rgb.shape[:2]
    res = _get_landmarker().detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    faces = [_points(lm, w, h) for lm in res.face_landmarks or []]
    if not faces:
        raise NoFace('no face found in the picture')
    out = []
    for k, p in enumerate(faces):
        shapes = res.face_blendshapes[k] if res.face_blendshapes else []
        out.append((p, {c.category_name: float(min(max(c.score, 0.0), 1.0)) for c in shapes}))
    return sorted(out, key=lambda f: -float(np.ptp(f[0][:, 0]) * np.ptp(f[0][:, 1])))
