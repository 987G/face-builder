"""Face points from any picture: Google MediaPipe's face landmarker (tasks API, IMAGE mode).

478 points per face: 468 face-mesh points (MediaPipe's canonical numbering) plus 10 iris points. x, y are pixels in
the picture as loaded by load_picture (upright, longest side at most MAX_SIDE); z is MediaPipe's relative depth,
scaled by the picture width like x (smaller = nearer the camera).

Threads: MediaPipe's Python API has no thread setting (BaseOptions takes the model and a CPU / GPU delegate,
FaceLandmarkerOptions no threads), so its own pool cannot be capped from here. With FACESCAN_THREADS set, creating the
landmarker applies OpenCV's process-wide cap (identity.cap_opencv): face points come first in every match, before the
other OpenCV users."""
import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .errors import BadPicture

MODEL = Path(__file__).resolve().parent / 'data' / 'face_landmarker.task'
MAX_SIDE = 2048
N_POINTS = 478
OTHER_SHARE = 0.6                # others: a face this wide beside the largest may be the one that was meant
LEAN_DEG = 20.0                  # upright: a face leaning more may be a picture lying on its side
HEIC_BRANDS = (b'heic', b'heix', b'heim', b'heis', b'hevc', b'hevx', b'mif1', b'msf1')
WINDOWS = (0.6, 0.35)            # a picture without a face: windows of these shares of its shorter side
MIN_WINDOW = 160                 # pixels: a smaller window holds no face big enough to match


class NoFace(BadPicture):
    """No face found in the picture."""


def load_picture(path: Path) -> np.ndarray:
    """(H, W, 3) uint8 RGB in sRGB: EXIF orientation applied, longest side scaled down to at most MAX_SIDE. path: a file
    or an open one; an iPhone's HEIC is read by heic."""
    with _open(path) as im:
        profile = im.info.get('icc_profile')
        im = ImageOps.exif_transpose(im)
        im = _to_srgb(im.convert('RGB'), profile)
        w, h = im.size
        s = MAX_SIDE / max(w, h)
        if s < 1:
            im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
        return np.asarray(im, dtype=np.uint8).copy()


def _open(path):
    try:
        return Image.open(path)
    except Image.UnidentifiedImageError:
        from . import heic
        if hasattr(path, 'read'):
            path.seek(0)
        data = path.read() if hasattr(path, 'read') else Path(path).read_bytes()
        if not heic.is_heic(data):
            raise
        rgb, profile = heic.read(data)
        im = Image.fromarray(rgb)
        im.info['icc_profile'] = profile
        return im


def _to_srgb(im, profile):
    """A picture in a phone's wider Display P3 colours in sRGB: read as they are, skin and hair look duller."""
    if not profile:
        return im
    try:
        from PIL import ImageCms
        source = ImageCms.ImageCmsProfile(io.BytesIO(profile))
        if 'P3' not in ImageCms.getProfileDescription(source):
            return im
        return ImageCms.profileToProfile(im, source, ImageCms.createProfile('sRGB'), outputMode='RGB') or im
    except (ImportError, OSError, ValueError, TypeError):
        return im
    except Exception as e:                               # ImageCms.PyCMSError: a profile it cannot use
        if type(e).__name__ != 'PyCMSError':
            raise
        return im


def unreadable(data: bytes) -> str:
    """What to tell the player about a file load_picture cannot open."""
    if data[4:8] == b'ftyp' and data[8:12] in HEIC_BRANDS:
        return ("this iPhone photo (HEIC) is damaged or of a kind the tool can't open: save it as a JPG first, or take a "
                'screenshot of it and use that')
    return 'not a picture the tool can read (use a PNG or JPG)'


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


def upright(rgb: np.ndarray) -> tuple:
    """(picture, points, scores) of detect_with_scores with the picture turned by quarters so that its largest face
    stands: a sideways photo without the EXIF turn (a screenshot, a converted file) is measured badly as it lies. A face
    that leans more than LEAN_DEG, or none: the other quarter turns are tried and the straightest face is taken."""
    best = None
    for k in range(4):
        turned = rgb if k == 0 else np.rot90(rgb, k).copy()
        try:
            points, scores = detect_with_scores(turned)
        except NoFace:
            continue
        lean = abs(roll(points))
        if best is None or lean < best[0]:
            best = (lean, turned, points, scores)
        if k == 0 and lean <= LEAN_DEG:
            break
    if best is None:
        raise NoFace('no face found in the picture')
    return best[1:]


def others(rgb: np.ndarray, points) -> int:
    """How many more faces the picture shows that are at least OTHER_SHARE as wide as this one, its largest."""
    try:
        found = detect_all_with_scores(rgb)
    except NoFace:
        return 0
    width = float(np.ptp(np.asarray(points, float)[:, 0]))
    return max(sum(float(np.ptp(p[:, 0])) >= OTHER_SHARE * width for p, _ in found) - 1, 0)


def roll(points) -> float:
    """Degrees a face leans in the picture (0: standing, 180: upside down), from its eyes to its mouth."""
    p = np.asarray(points, float)[:, :2]
    x, y = p[[61, 291, 13, 14]].mean(0) - p[[33, 133, 263, 362]].mean(0)
    return float(np.degrees(np.arctan2(-x, y)))


def detect_all_with_scores(rgb: np.ndarray, windows: bool = True) -> list:
    """[(points, scores)] of every face the landmarker finds (at most 4), largest first (biggest point bounding box,
    the first of equal ones kept first). None in the whole picture: it is searched again window by window (windows),
    for a face that is small in a big picture. Raises NoFace when there is none."""
    import mediapipe as mp
    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f'expected (H, W, 3) RGB, got {rgb.shape}')
    h, w = rgb.shape[:2]
    res = _get_landmarker().detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    faces = [_points(lm, w, h) for lm in res.face_landmarks or []]
    if not faces:
        if windows:
            return _in_windows(rgb)
        raise NoFace('no face found in the picture')
    out = []
    for k, p in enumerate(faces):
        shapes = res.face_blendshapes[k] if res.face_blendshapes else []
        out.append((p, {c.category_name: float(min(max(c.score, 0.0), 1.0)) for c in shapes}))
    return _largest_first(out)


def _largest_first(faces: list) -> list:
    return sorted(faces, key=lambda f: -float(np.ptp(f[0][:, 0]) * np.ptp(f[0][:, 1])))


def _in_windows(rgb: np.ndarray) -> list:
    """detect_all_with_scores of half-overlapping square windows, the largest size with a face in it (MediaPipe shrinks
    the picture before it looks, so a player standing in a stadium has no face in the whole of it)."""
    h, w = rgb.shape[:2]
    for size in WINDOWS:
        side = round(min(h, w) * size)
        if side < MIN_WINDOW:
            break
        found = []
        for y in _starts(h, side):
            for x in _starts(w, side):
                try:
                    faces = detect_all_with_scores(rgb[y:y + side, x:x + side], windows=False)
                except NoFace:
                    continue
                for p, scores in faces:
                    p[:, :2] += (x, y)
                    found.append((p, scores))
        if found:
            return _largest_first(found)
    raise NoFace('no face found in the picture')


def _starts(length: int, side: int) -> list:
    """Where windows of a side start along a length, each at most half a side after the one before."""
    n = int(np.ceil(max(length - side, 0) / (side / 2))) + 1
    return [int(v) for v in np.linspace(0, max(length - side, 0), n)]
